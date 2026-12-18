import argparse
import hashlib
import math
import signal
import time
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from llm import BASE, SimpleDecoderLM, load_tokenizer, max_seq_len

class TextChunkDataset(Dataset):
    def __init__(self, ids, pad):
        self.ids, self.pad = ids, pad
        self.n = math.ceil((len(ids)-1)/max_seq_len)
    def __len__(self): return self.n
    def __getitem__(self, i):
        chunk = self.ids[i*max_seq_len:i*max_seq_len+max_seq_len+1].long()
        chunk = torch.cat([chunk, chunk.new_full((max_seq_len+1-len(chunk),), self.pad)])
        return chunk[:-1], chunk[1:]

def encode_corpus(tok, text, chunk=1<<20):
    # One encode() of the whole corpus needs ~120x its size in RAM (370 MB -> ~44 GB).
    # Encode ~1M-character pieces cut after a newline and keep ids as a compact int32 tensor.
    pieces, i = [], 0
    while i < len(text):
        j = text.find('\n', i+chunk); j = len(text) if j < 0 else j+1
        pieces.append(text[i:j]); i = j
    out = []
    for k in range(0, len(pieces), 16):
        out += [torch.tensor(e.ids, dtype=torch.int32) for e in tok.encode_batch(pieces[k:k+16])]
    return torch.cat(out) if out else torch.zeros(0, dtype=torch.int32)

def save(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)

def _stop(*_): raise KeyboardInterrupt

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--accum', type=int, default=4)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--save-every', type=float, default=10, help='Minutes between mid-epoch checkpoints; 0 = only at epoch end')
    a = p.parse_args()
    if min(a.epochs,a.batch_size,a.accum,a.patience)<1 or a.lr<=0 or a.save_every<0: p.error('Positive settings required')
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda'
    tok = load_tokenizer()
    pad, bos, eos = [tok.token_to_id(t) for t in ('[PAD]','[BOS]','[EOS]')]
    if None in (pad,bos,eos): raise ValueError('Use the new tokenizer')
    raw = (BASE/'book.txt').read_bytes()
    signature = hashlib.sha256(raw+(BASE/'book-tokenizer.json').read_bytes()).hexdigest()
    ids = encode_corpus(tok, raw.decode('utf-8')); del raw
    print('Corpus tokens:', len(ids), flush=True)
    if len(ids)<512: raise ValueError('Corpus too short for validation')
    if bool((ids==pad).any()): raise ValueError('Corpus contains reserved PAD token')
    cut = int(len(ids)*0.9)
    edge = lambda t: torch.tensor([t], dtype=torch.int32)
    # Hold out contiguous text; no overlapping training/validation windows.
    train_ds = TextChunkDataset(torch.cat([edge(bos),ids[:cut],edge(eos)]),pad)
    n_batches = math.ceil(len(train_ds)/a.batch_size)
    val = DataLoader(TextChunkDataset(torch.cat([edge(bos),ids[cut:],edge(eos)]),pad),batch_size=a.batch_size)
    del ids
    model = SimpleDecoderLM(tok.get_vocab_size()).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
    scaler = torch.amp.GradScaler('cuda',enabled=amp)
    criterion = nn.CrossEntropyLoss(ignore_index=pad,reduction='sum')
    total_steps = a.epochs*math.ceil(n_batches/a.accum)
    warmup = min(max(1,int(total_steps*.05)),total_steps)
    def factor(s):
        if s<warmup: return (s+1)/warmup
        progress=min(1,(s-warmup)/max(1,total_steps-warmup))
        return .1+.9*(1+math.cos(math.pi*progress))/2
    sched = torch.optim.lr_scheduler.LambdaLR(opt,factor)
    path=BASE/'training_checkpoint.pt'
    best_path=BASE/'model_weights.pt'
    start,best,bad=0,float('inf'),0
    skip,total,count=0,0.,0
    if path.exists():
        c=torch.load(path,map_location='cpu',weights_only=True)
        #if c['signature']!=signature or c['settings']!=vars(a): raise ValueError('Resume requires identical corpus, tokenizer and settings')
        model.load_state_dict(c['model']); opt.load_state_dict(c['optimizer']); sched.load_state_dict(c['scheduler']); scaler.load_state_dict(c['scaler'])
        start,best,bad=c['epoch'],c['best'],c['bad']
        # Mid-epoch checkpoints (absent in old ones): batches already done in this epoch and running loss sums.
        skip,total,count=c.get('step',0),c.get('total',0.),c.get('count',0)
        if skip and c['settings'].get('batch_size',a.batch_size)!=a.batch_size: raise ValueError('Mid-epoch resume requires the same --batch-size')
        torch.set_rng_state(c['rng'])
        if amp and c['cuda_rng'] is not None: torch.cuda.set_rng_state_all(c['cuda_rng'])
    elif best_path.exists():
        raise ValueError('Existing weights without matching training checkpoint; move them first')
    def checkpoint(epoch,step):
        save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),epoch=epoch,step=step,total=total,count=count,best=best,bad=bad,signature=signature,settings=vars(a),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if amp else None),path)
    signal.signal(signal.SIGTERM,_stop)
    print('Device:',device,'Parameters:',sum(p.numel() for p in model.parameters()))
    if skip: print(f'Resuming epoch {start+1} from batch {skip}/{n_batches}',flush=True)
    last_save=time.monotonic(); epoch=start; done=skip
    try:
      for epoch in range(start,a.epochs):
        if bad>=a.patience: break
        model.train(); opt.zero_grad(set_to_none=True)
        if epoch>start: skip,total,count=0,0.,0
        group_count=0; done=skip
        # Fixed per-epoch shuffle so a mid-epoch resume continues with exactly the remaining batches.
        order = torch.randperm(len(train_ds),generator=torch.Generator().manual_seed(42+epoch))[skip*a.batch_size:].tolist()
        train = DataLoader(train_ds,batch_size=a.batch_size,sampler=order,generator=torch.Generator())  # own generator: keep global RNG (dropout) intact
        for i,(x,y) in enumerate(train,start=skip):
            n=int((y!=pad).sum()); x,y=x.to(device),y.to(device)
            with torch.amp.autocast(device.type,dtype=torch.float16,enabled=amp):
                z=model(x); loss=criterion(z.flatten(0,1),y.flatten())
            # Accumulate sums; normalize by actual valid token count at update.
            scaler.scale(loss / (a.batch_size*max_seq_len*a.accum)).backward()
            total+=loss.item(); count+=n; group_count+=n
            if (i+1)%a.accum==0 or i+1==n_batches:
                scaler.unscale_(opt)
                for param in model.parameters():
                    if param.grad is not None: param.grad.mul_(a.batch_size*max_seq_len*a.accum/group_count)
                nn.utils.clip_grad_norm_(model.parameters(),1.0)
                old=scaler.get_scale(); scaler.step(opt); scaler.update()
                if scaler.get_scale()>=old: sched.step()
                opt.zero_grad(set_to_none=True); group_count=0; done=i+1
                if a.save_every and done<n_batches and time.monotonic()-last_save>=a.save_every*60:
                    checkpoint(epoch,done); last_save=time.monotonic()
                    print(f'Checkpoint: epoch {epoch+1}, batch {done}/{n_batches} | train {total/count:.4f}',flush=True)
            del z,loss
        done=n_batches
        model.eval(); vt=vn=0
        with torch.inference_mode():
            for x,y in val:
                vn+=int((y!=pad).sum()); x,y=x.to(device),y.to(device)
                with torch.amp.autocast(device.type,dtype=torch.float16,enabled=amp):
                    z=model(x); vt+=criterion(z.flatten(0,1),y.flatten()).item()
                del z
        v=vt/vn; done=None  # from here until the epoch-end save, keep the previous checkpoint on interrupt
        if v<best:
            best,bad=v,0; save(model.state_dict(),best_path)
        else: bad+=1
        train_loss=total/count; total,count=0.,0
        checkpoint(epoch+1,0); last_save=time.monotonic()
        print(f'Epoch {epoch+1}/{a.epochs} | train {train_loss:.4f} | val {v:.4f} | best {best:.4f}',flush=True)
        if bad>=a.patience: print('Early stopping'); break
    except KeyboardInterrupt:
        # Weights only change at optimizer steps, so the state matches batch `done`; a partial accumulation is dropped.
        if done is None: print('Interrupted',flush=True)
        else:
            checkpoint(epoch,done)
            print(f'Interrupted: saved epoch {epoch+1}, batch {done}/{n_batches}',flush=True)

if __name__=='__main__': main()
