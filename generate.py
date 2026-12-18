import argparse
import base64
import math
import queue
import re
import subprocess
import sys
import threading
import torch
from llm import BASE, SimpleDecoderLM, load_tokenizer, max_seq_len

class WindowsSpeechStream:
    def __init__(self):
        if sys.platform != 'win32':
            raise RuntimeError('Windows text-to-speech is only available on Windows')
        script = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$synthType = [Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows,ContentType=WindowsRuntime]
$voice = $synthType::AllVoices | Where-Object {
    $_.DisplayName -eq 'Microsoft Pavel' -and $_.Language -like 'ru-*'
} | Select-Object -First 1
if (-not $voice) { throw 'The Microsoft Pavel Russian Windows voice is not installed.' }
$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$streamType = [Windows.Media.SpeechSynthesis.SpeechSynthesisStream,Windows,ContentType=WindowsRuntime]
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and
    $_.GetGenericArguments().Count -eq 1 -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
if (-not $asTask) { throw 'Windows Runtime async support is unavailable.' }
$synth.Voice = $voice
try {
    $encoded = [Console]::In.ReadLine()
    while ($null -ne $encoded) {
        $text = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($encoded))
        $stream = $null
        $reader = $null
        $memory = $null
        $player = $null
        try {
            $operation = $synth.SynthesizeTextToStreamAsync($text)
            $task = $asTask.MakeGenericMethod($streamType).Invoke($null,@($operation))
            $stream = $task.GetAwaiter().GetResult()
            $reader = New-Object Windows.Storage.Streams.DataReader($stream.GetInputStreamAt(0))
            $loadTask = $asTask.MakeGenericMethod([uint32]).Invoke($null,@($reader.LoadAsync([uint32]$stream.Size)))
            $null = $loadTask.GetAwaiter().GetResult()
            $bytes = New-Object byte[] ([int]$stream.Size)
            $reader.ReadBytes($bytes)
            $memory = New-Object System.IO.MemoryStream(,$bytes)
            $player = New-Object System.Media.SoundPlayer($memory)
            $player.PlaySync()
        }
        finally {
            if ($player) { $player.Dispose() }
            if ($memory) { $memory.Dispose() }
            if ($reader) { $reader.Dispose() }
            if ($stream) { $stream.Dispose() }
        }
        $encoded = [Console]::In.ReadLine()
    }
}
finally {
    $synth.Dispose()
}
"""
        self._process = subprocess.Popen(
            ['powershell.exe', '-NoLogo', '-NoProfile', '-NonInteractive', '-Command', script],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', errors='replace',
        )
        self._chunks = queue.Queue()
        self._buffer = ''
        self._write_error = None
        self._stderr = ''
        self._writer = threading.Thread(target=self._write_chunks)
        self._stderr_reader = threading.Thread(target=self._read_stderr)
        self._writer.start()
        self._stderr_reader.start()

    def feed(self, text):
        self._buffer += text
        while True:
            match = re.search(r'\.+(?:["”»)]*)\s+', self._buffer)
            if not match:
                break
            end = match.end()
            chunk, self._buffer = self._buffer[:end].strip(), self._buffer[end:].lstrip()
            if chunk:
                self._chunks.put(chunk)

    def _write_chunks(self):
        try:
            while True:
                text = self._chunks.get()
                if text is None:
                    break
                encoded = base64.b64encode(text.encode('utf-8')).decode('ascii')
                self._process.stdin.write(encoded + '\n')
                self._process.stdin.flush()
        except OSError as e:
            self._write_error = e
        finally:
            try:
                self._process.stdin.close()
            except OSError as e:
                if self._write_error is None:
                    self._write_error = e

    def _read_stderr(self):
        self._stderr = self._process.stderr.read()

    def finish(self):
        final_chunk = self._buffer.strip()
        if final_chunk:
            self._chunks.put(final_chunk)
        self._buffer = ''
        self._chunks.put(None)
        self._writer.join()
        returncode = self._process.wait()
        self._stderr_reader.join()
        if returncode:
            detail = self._stderr.strip() or f'PowerShell exited with status {returncode}'
            raise RuntimeError(f'Windows text-to-speech failed: {detail}')
        if self._write_error:
            raise RuntimeError('Could not send generated text to Windows text-to-speech') from self._write_error

@torch.inference_mode()
def generate_text(model, tokenizer, prompt, max_new_tokens=550, temperature=1.6,
                  top_k=20, top_p=.9, repetition_penalty=1.2, stream=False, speech=True):
    if max_new_tokens<0 or not math.isfinite(temperature) or temperature<0 or top_k<0 or not 0<top_p<=1 or not math.isfinite(repetition_penalty) or repetition_penalty<1:
        raise ValueError('Invalid generation settings')
    device=next(model.parameters()).device
    bos,eos=tokenizer.token_to_id('[BOS]'),tokenizer.token_to_id('[EOS]')
    ids=[bos]+tokenizer.encode(prompt).ids
    blocked=[tokenizer.token_to_id(t) for t in ('[PAD]','[UNK]','[BOS]')]
    # DecodeStream handles byte fragments and whitespace without adding spaces.
    if stream or speech:
        from tokenizers.decoders import DecodeStream
        decoder=DecodeStream(skip_special_tokens=True)
        for token in ids:
            part=decoder.step(tokenizer,token)
            if part:
                if stream: print(part,end='',flush=True)
                if speech: speech.feed(part)
    for _ in range(max_new_tokens):
        x=torch.tensor([ids[-max_seq_len:]],device=device)
        logits=model(x,last_only=True)[0,-1].float()
        seen=list(set(ids[-max_seq_len:]))
        scores=logits[seen]
        logits[seen]=torch.where(scores<0,scores*repetition_penalty,scores/repetition_penalty)
        logits[blocked]=-torch.inf
        if temperature==0: token=int(logits.argmax())
        else:
            logits/=temperature
            if top_k:
                threshold=logits.topk(min(top_k,logits.numel())).values[-1]
                logits.masked_fill_(logits<threshold,-torch.inf)
            if top_p<1:
                values,indices=logits.sort(descending=True)
                cumulative=values.softmax(-1).cumsum(-1)
                remove=cumulative>top_p
                remove[1:]=remove[:-1].clone(); remove[0]=False
                logits[indices[remove]]=-torch.inf
            token=int(torch.multinomial(logits.softmax(-1),1))
        if token==eos: break
        ids.append(token)
        if stream or speech:
            part=decoder.step(tokenizer,token)
            if part:
                if stream: print(part,end='',flush=True)
                if speech: speech.feed(part)
    return tokenizer.decode(ids)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('prompt'); p.add_argument('--tokens',type=int,default=300)
    p.add_argument('--temperature',type=float,default=.3); p.add_argument('--top-k',type=int,default=20)
    p.add_argument('--top-p',type=float,default=.9); p.add_argument('--repetition-penalty',type=float,default=1.2)
    p.add_argument('--no-stream',action='store_true'); p.add_argument('--speak',action='store_true',help='Speak the generated text with the Microsoft Pavel Russian Windows voice'); a=p.parse_args()
    tok=load_tokenizer(); device='cuda' if torch.cuda.is_available() else 'cpu'
    model=SimpleDecoderLM(tok.get_vocab_size()).to(device)
    model.load_state_dict(torch.load(BASE/'model_weights.pt',map_location='cpu',weights_only=True)); model.eval()
    speaker=WindowsSpeechStream() if a.speak else None
    try:
        result=generate_text(model,tok,a.prompt,a.tokens,a.temperature,a.top_k,a.top_p,a.repetition_penalty,not a.no_stream,speaker)
    finally:
        if speaker: speaker.finish()
    if a.no_stream: print(result)
    else: print()

if __name__=='__main__': main()
