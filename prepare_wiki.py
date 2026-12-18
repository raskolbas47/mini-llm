"""Build book2.txt: a cleaned random sample of Russian Wikipedia articles.

Source: Hugging Face dataset wikimedia/wikipedia, snapshot 20231101.ru (plain text, CC BY-SA).
Each of its 21 parquet shards (~550 MB) holds ~1.1 GB of text; the whole of ruwiki is ~8-9 GB.

    pip install pyarrow
    python prepare_wiki.py --mb 300            # -> book2.txt, about 300 MB
    python prepare_wiki.py --mb 300 --shards 0 1
"""
import argparse
import random
import re
import unicodedata
import urllib.request
from pathlib import Path

URL = 'https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.ru/train-{:05d}-of-00021.parquet'
BASE = Path(__file__).resolve().parent
# Trailing reference sections: everything from the first of these headings on is dropped.
TAIL = re.compile(r'\n(Примечания|Литература|Ссылки|См\. также|Источники|Комментарии|Сноски|Библиография|Галерея)\s*\n')
EMPTY_PARENS = re.compile(r'\s*\((?:[\s,;:.—–-]*)\)')
HOLE = re.compile(r'\S  +\S')  # double space between words: a number or template was removed here
SPECIAL = re.compile(r'\[(?:PAD|BOS|EOS|UNK)\]')

def clean(text):
    m = TAIL.search(text)
    if m: text = text[:m.start()]
    text = unicodedata.normalize('NFD', text).replace('\u0301', '').replace('\u0300', '')
    text = unicodedata.normalize('NFC', text)
    text = text.replace('\xa0', ' ').replace('\u200b', '').replace('\ufeff', '')
    text = SPECIAL.sub('', text)
    text = EMPTY_PARENS.sub('', text)
    paras = []
    for p in text.split('\n'):
        p = p.strip()
        # Keep prose: drop headings, list items and short fragments, and paragraphs with template holes.
        if len(p) < 80 or HOLE.search(p) or p.count('|') > 2: continue
        paras.append(p)
    # Disambiguation and list-like pages: mostly short one-line entries; keep articles with real prose.
    if not paras or sum(map(len, paras)) / len(paras) < 250 or max(map(len, paras)) < 400: return ''
    return '\n'.join(paras)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mb', type=float, default=300, help='Target size of the output in MB')
    ap.add_argument('--shards', type=int, nargs='+', default=[0], help='Shard numbers 0-20 to sample from')
    ap.add_argument('--out', default=str(BASE / 'book2.txt'))
    ap.add_argument('--cache', default=str(BASE / 'wiki_cache'))
    a = ap.parse_args()
    import pyarrow.parquet as pq
    cache = Path(a.cache); cache.mkdir(exist_ok=True)
    texts = []
    for s in a.shards:
        f = cache / f'ru-{s:05d}.parquet'
        if not f.exists():
            print('Downloading shard', s, flush=True)
            tmp = f.with_suffix('.tmp'); urllib.request.urlretrieve(URL.format(s), tmp); tmp.replace(f)
        texts += pq.read_table(f, columns=['text']).column('text').to_pylist()
    random.Random(42).shuffle(texts)
    limit, size, n = int(a.mb * 2**20), 0, 0
    out = Path(a.out); tmp = out.with_suffix('.tmp')
    with open(tmp, 'w', encoding='utf-8', newline='\n') as w:
        for t in texts:
            t = clean(t)
            if len(t) < 500: continue
            b = len(t.encode()) + 2
            if size + b > limit: break
            w.write(t + '\n\n'); size += b; n += 1
    tmp.replace(out)
    print(f'{out.name}: {n} articles, {size / 2**20:.0f} MB')
    if size < limit * 0.95: print('Sample ran out: add shards, e.g. --shards 0 1')

if __name__ == '__main__': main()
