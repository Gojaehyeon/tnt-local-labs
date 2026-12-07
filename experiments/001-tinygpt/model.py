"""
2단계: GPT 본체 (Day 001 §1 임베딩, §4 비선형, §5 어텐션)

Transformer decoder-only. 아래 순서로 데이터가 흐른다.

  토큰 ID ──임베딩──▶ 벡터 ──[어텐션 → FFN] × L층──▶ 벡터 ──출력층──▶ 다음 글자 확률

각 함수 이름 옆에 Day 001의 수식을 적어 두었다.
"""
import math
import mlx.core as mx
import mlx.nn as nn


class CausalSelfAttention(nn.Module):
    """
    §5  Attention(Q,K,V) = softmax(QKᵀ / √d_k) V

    - Q = X·W_Q, K = X·W_K, V = X·W_V  (세 행렬이 학습 파라미터)
    - causal mask: 미래 글자는 볼 수 없다 (GPT는 왼쪽→오른쪽)
    - 멀티헤드: d_model을 n_head개로 쪼개 각자 다른 관련성을 본다
    """

    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_head = d_model // n_head
        # W_Q, W_K, W_V 를 한 행렬로 묶어 한 번에 곱한다 (결과를 3등분)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)   # 헤드 합친 뒤 섞기

    def __call__(self, x: mx.array, return_attn: bool = False):
        B, T, D = x.shape                       # 배치, 글자 수, 차원
        q, k, v = mx.split(self.qkv(x), 3, axis=-1)          # 각 (B, T, D)

        # (B, T, D) → (B, n_head, T, d_head): 헤드별로 나눠 세운다
        def heads(t):
            return t.reshape(B, T, self.n_head, self.d_head).transpose(0, 2, 1, 3)
        q, k, v = heads(q), heads(k), heads(v)

        # ① 관련성 점수 = Q·Kᵀ, 그리고 √d_k 로 나눔 (§5 '분산 커져 softmax 포화' 방지)
        scores = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(self.d_head)   # (B, h, T, T)

        # ② causal mask: t번째 글자는 0..t 까지만. 미래 칸은 -∞ → softmax 후 0
        mask = mx.triu(mx.full((T, T), -mx.inf), k=1)
        scores = scores + mask

        # ③ softmax: 양수, 합 1, 순서 보존 (§5 '제곱함수는 부적합')
        attn = mx.softmax(scores, axis=-1)

        # ④ Value 가중합: 관련성 비율로 정보를 섞는다
        out = attn @ v                                       # (B, h, T, d_head)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, D)     # 헤드 다시 합침
        out = self.proj(out)
        return (out, attn) if return_attn else out


class FeedForward(nn.Module):
    """
    §4  선형 → 비선형(GELU) → 선형.  '선형만 쌓으면 선형'이라 비선형이 필요.
    확장 비율 4배는 원본 Transformer 관례 (§8의 12ld² 식에 들어가는 그 4).
    어텐션이 '어디서 가져올지'라면 FFN은 '가져온 걸로 무엇을 계산할지'. 지식 대부분이 여기 산다.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.up = nn.Linear(d_model, 4 * d_model)
        self.down = nn.Linear(4 * d_model, d_model)

    def __call__(self, x):
        return self.down(nn.gelu(self.up(x)))


class Block(nn.Module):
    """
    §3  Residual Connection: x + f(x).  미분이 '1 + f'' 이라 100층을 지나도 기울기가 0으로 안 죽는다.
    LayerNorm: 벡터를 평균 0·분산 1로 맞춰 학습 안정화. (Pre-LN: 정규화를 먼저 하고 서브층에 넣음)
    """

    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model)

    def __call__(self, x, return_attn=False):
        if return_attn:
            a, attn = self.attn(self.ln1(x), return_attn=True)
            x = x + a
            x = x + self.ffn(self.ln2(x))
            return x, attn
        x = x + self.attn(self.ln1(x))     # 잔차 1
        x = x + self.ffn(self.ln2(x))      # 잔차 2
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size: int, ctx: int, d_model: int, n_layer: int, n_head: int):
        super().__init__()
        self.ctx = ctx
        # §1  토큰 임베딩: ID → d_model 차원 벡터. 학습으로 '의미'가 자리 잡는 곳
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        # §5  위치 임베딩: 어텐션은 순서를 모르므로 '몇 번째 글자인지'를 따로 더해준다
        #     (원본은 sin/cos 고정식, GPT-2는 학습식, 요즘은 RoPE. 여기선 가장 단순한 학습식)
        self.pos_emb = nn.Embedding(ctx, d_model)
        self.blocks = [Block(d_model, n_head) for _ in range(n_layer)]
        self.ln_f = nn.LayerNorm(d_model)
        # 출력층: 벡터 → 어휘 크기만큼의 점수(logit). softmax 하면 다음 글자 확률
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def __call__(self, idx: mx.array, return_attn: bool = False):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(mx.arange(T))   # (B, T, d_model)
        attns = []
        for blk in self.blocks:
            if return_attn:
                x, a = blk(x, return_attn=True)
                attns.append(a)
            else:
                x = blk(x)
        logits = self.head(self.ln_f(x))                      # (B, T, vocab)
        return (logits, attns) if return_attn else logits

    def generate(self, idx: mx.array, n_new: int, temperature: float = 1.0, key=None):
        """한 글자씩: 확률 계산 → 하나 뽑기 → 뒤에 붙이기 → 반복. (§'토큰' 설명의 그 루프)"""
        key = key if key is not None else mx.random.key(0)
        for _ in range(n_new):
            key, sub = mx.random.split(key)
            logits = self(idx[:, -self.ctx :])[:, -1, :] / temperature   # 마지막 자리 점수만
            nxt = mx.random.categorical(logits, key=sub)[:, None]         # 확률대로 하나 뽑기
            idx = mx.concatenate([idx, nxt], axis=1)
        return idx


def n_params(model) -> int:
    from mlx.utils import tree_flatten
    return sum(v.size for _, v in tree_flatten(model.parameters()))
