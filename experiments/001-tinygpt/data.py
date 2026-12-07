"""
1단계: 글자를 숫자로 (Day 001 §1 '토큰 ID는 단순한 식별자다')

문자 단위 토크나이저. 텍스트에 등장하는 글자 하나하나에 번호를 붙인다.
실제 LLM은 BPE로 글자 묶음에 번호를 붙이지만(Qwen4는 25만 개), 원리는 같다.
"""
import mlx.core as mx


class CharTokenizer:
    def __init__(self, text: str):
        chars = sorted(set(text))          # 등장한 글자 전부, 정렬
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}   # 글자 → 번호
        self.itos = {i: ch for i, ch in enumerate(chars)}   # 번호 → 글자

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)


def load(path: str, train_ratio: float = 0.9):
    text = open(path, encoding="utf-8").read()
    tok = CharTokenizer(text)
    ids = mx.array(tok.encode(text), dtype=mx.int32)
    n = int(len(ids) * train_ratio)
    return tok, ids[:n], ids[n:]          # 학습용 90%, 검증용 10%


def get_batch(data: mx.array, batch_size: int, ctx: int, key: mx.array):
    """
    무작위 위치에서 길이 ctx짜리 조각을 batch_size개 뽑는다.
    x = 조각, y = 그 조각을 한 글자 오른쪽으로 민 것.
    즉 x[t]를 보고 y[t] = x[t+1]을 맞히는 게 '다음 토큰 예측'이다.
    """
    starts = mx.random.randint(0, len(data) - ctx - 1, (batch_size,), key=key)
    x = mx.stack([data[s : s + ctx] for s in starts.tolist()])
    y = mx.stack([data[s + 1 : s + ctx + 1] for s in starts.tolist()])
    return x, y


if __name__ == "__main__":
    tok, train, val = load("data/shakespeare.txt")
    print(f"어휘 크기: {tok.vocab_size}글자")
    print(f"어휘: {''.join(tok.itos[i] for i in range(tok.vocab_size))!r}")
    print(f"학습 토큰 {len(train):,}개, 검증 토큰 {len(val):,}개")
    s = "Speak, speak."
    print(f"\n{s!r} → {tok.encode(s)}")
    print(f"복원 → {tok.decode(tok.encode(s))!r}")
    x, y = get_batch(train, batch_size=2, ctx=8, key=mx.random.key(0))
    print("\n배치 예시 (ctx=8):")
    for i in range(2):
        print(f"  x: {tok.decode(x[i])!r:14} → y: {tok.decode(y[i])!r}")
    print("  x의 t번째 글자를 보고 y의 t번째(= x의 t+1번째) 글자를 맞힌다")
