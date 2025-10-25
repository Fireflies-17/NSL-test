from os import environ
environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import torch
import time
import math
torch.set_printoptions(8)

# KV cache，用于存储每一层的 key 和 value
# 结构为 [layer_idx][ ] 其中 0 为 key cache, 1 为 value cache
kv_cache = None

def gelu(x):
    """
        Task: Use the torch API to implement the approximate calculation formula of the `GELU`
        activation function. The formula is as follows (you need to paste it into the latex
        online conversion website)
        Website: https://www.latexlive.com/
        Formula: \frac{1}{2} x\left[1+\tanh \left(\sqrt{\frac{2}{\pi}}\left(x+0.044715 x^{3}\right)\right)\right]
        
        Input: Tensor
        Output: Tensor
    """

    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))


def softmax(x):
    """
        Task: Use torch API to implement `softmax` function, search the specific formula by yourself
        Input: Tensor
        Output: Tensor
    """

    # 防止溢出
    exp_x = torch.exp(x - torch.max(x, dim=-1, keepdim=True)[0])
    
    return exp_x / torch.sum(exp_x, dim=-1, keepdim=True)


def layer_norm(x, g_b, eps:float = 1e-5):
    """
        Task: Use torch API to implement `layernorm` function, search `layernorm` by yourself
        Input: 
            x: Tensor
            g_b: dictionary that load from gpt2 weight. g-gamma and b-bias are the keys
        Output: Tensor
    """
    g, b = torch.Tensor(g_b['g']), torch.Tensor(g_b['b'])
    
    # 计算均值
    mean = torch.mean(x, dim=-1, keepdim=True)
    # 计算方差
    variance = torch.var(x, dim=-1, keepdim=True, unbiased=False)
    # 对 x 进行标准化
    x_normalized = (x - mean) / torch.sqrt(variance + eps)

    return g * x_normalized + b

def linear(x, w_b):  # [m, in], [in, out], [out] -> [m, out]
    """
        Task: implement linear layer 
        Input: 
            x: Tensor
            w_b: dictionary that load from gpt2 weight. w-weight and b-bias are the keys
        Output: Tensor
    """
    w, b = w_b['w'], w_b['b']

    w = torch.Tensor(w)
    b = torch.Tensor(b)

    return x @ w + b
    

def ffn(x, mlp):  # [n_seq, n_embd] -> [n_seq, n_embd]
    """
        Task: use `gelu` `linear` to implement ffn
        Notes: x --linear--> --gelu--> --linear--> output
        Input: 
            x: Tensor
            mlp: dictionary that load from gpt2 weight. w_b1 and w_b2 are the params of two linear layer
        Output: Tensor
    """
    w_b1, w_b2 = mlp['c_fc'], mlp['c_proj']

    x = linear(x, w_b1)
    x = gelu(x)
    x = linear(x, w_b2)

    return x


def attention(q, k, v, mask):  # [n_q, d_k], [n_k, d_k], [n_k, d_v], [n_q, n_k] -> [n_q, d_v]
    """
        Task: use torch API to implement attention computation according to formula(1) of the following paper
              where d_k account for the last dimension of `k`
        Paper: https://arxiv.org/abs/1706.03762
        Input: 
            q: Tensor
            k: Tensor (可能包含历史的 key)
            v: Tensor (可能包含历史的 value)
            mask: Tensor
            mlp: dictionary that load from gpt2 weight. w_b1 and w_b2 are the params of two linear layer
        Output: Tensor
    """

    # 获取 k 的维度
    d_k = k.shape[-1]
    # 计算注意力分数
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)
    # 应用掩码
    scores = scores + mask
    # 应用 softmax
    attention_weights = softmax(scores)

    return attention_weights @ v

def mha(x, attn, n_head, layer_idx=None, use_cache=False):  # [n_seq, n_embd] -> [n_seq, n_embd]
    """
        Task: Complete the code of the multi-head attention
        
        Input: 
            x: Tensor
            attn: dictionary that load from gpt2 weight. c_attn and c_proj are the params of two linear layer
            n_head: number of head
            layer_idx: 当前层的索引，用于访问 KV cache
            use_cache: 是否使用 KV cache
        Output: Tensorying multi-head attention and linear transformation, shape [n_seq, n_embd].
    """
    global kv_cache
    
    c_attn, c_proj = attn['c_attn'], attn['c_proj']
    # qkv projection
    x = linear(x, c_attn)  # [n_seq, n_embd] -> [n_seq, 3*n_embd]
    
    # Split into qkv
    """
        Task: Split the q,k,v matrix from the tensor x
        Notes: [n_seq, 3*n_embd] -> 3 * [n_seq, n_embd]
    """
    qkv = torch.split(x, x.shape[-1] // 3, dim=-1)
    q, k, v = qkv[0], qkv[1], qkv[2]
    
    # KV cache: 如果使用 cache，则拼接历史 k 和 v
    if use_cache and kv_cache is not None and layer_idx is not None:
        if kv_cache[layer_idx][0] is not None:
            # 拼接历史的 key 和 value
            k = torch.cat([kv_cache[layer_idx][0], k], dim=0)
            v = torch.cat([kv_cache[layer_idx][1], v], dim=0)
        # 更新 cache
        kv_cache[layer_idx][0] = k
        kv_cache[layer_idx][1] = v

    # Split into heads
    q_heads = q.chunk(n_head, dim=-1)
    k_heads = k.chunk(n_head, dim=-1)
    v_heads = v.chunk(n_head, dim=-1)
    qkv_heads = list(zip(q_heads, k_heads, v_heads))  # [n_head, 3, n_seq, n_embd/n_head]

    # Causal mask to hide future inputs from being attended to
    """
        Task: Construct mask matrix
        Notes: 
            | 0  -inf -inf ... -inf |
            | 0    0  -inf ... -inf |
            | 0    0    0  ... -inf |
            |...  ...  ... ...  ... | 
            | 0    0    0  ...   0  |
        Mask is a tensor whose dimension is [n_seq, n_seq]
        
        当使用 cache 时，mask 矩阵的构建需要考虑历史长度
    """
    n_seq_q = q.shape[0]  # 当前查询序列长度
    n_seq_k = k.shape[0]  # key 序列长度（包含历史）
    
    if use_cache and n_seq_q == 1:
        # 推理阶段，每次只处理一个新 token，不需要遮挡
        causal_mask = torch.zeros(n_seq_q, n_seq_k)
    else:
        # 训练阶段或首次推理，构建完整的下三角矩阵
        causal_mask = torch.triu(torch.ones(n_seq_q, n_seq_k) * float('-inf'), diagonal=n_seq_k - n_seq_q + 1)

    # Perform attention over each head
    out_heads = [attention(q, k, v, causal_mask) for q, k, v in qkv_heads]  # n_head * [n_seq, n_embd/n_head]
    
    # Merge heads
    """
        Task: merge multi-heads results
        Notes: n_head * [n_seq, n_embd/n_head] --> [n_seq, n_embd]
    """
    x = torch.cat(out_heads, dim=-1)
    
    # Out projection
    x = linear(x, c_proj)  # [n_seq, n_embd] -> [n_seq, n_embd]
    
    return x


def transformer_block(x, block, n_head, layer_idx=None, use_cache=False):  # [n_seq, n_embd] -> [n_seq, n_embd]
    mlp, attn, ln_1, ln_2 = block['mlp'], block['attn'], block['ln_1'], block['ln_2']
    
    # multi-head causal self attention
    x = x + mha(layer_norm(x, ln_1), attn, n_head=n_head, layer_idx=layer_idx, use_cache=use_cache)  # [n_seq, n_embd] -> [n_seq, n_embd]

    # position-wise feed forward network
    x = x + ffn(layer_norm(x, ln_2), mlp)  # [n_seq, n_embd] -> [n_seq, n_embd]

    return x


def gpt2(inputs, params, n_head, use_cache=False):  # [n_seq] -> [n_seq, n_vocab]
    """
    增加 use_cache 参数
        当 use_cache=True 时:
            如果是 prefill 第一次调用，inputs 是完整的 prompt
            如果是 decode 后续调用，inputs 只包含最新生成的 token
    """
    global kv_cache
    
    wte, wpe, blocks, ln_f = params['wte'], params['wpe'], params['blocks'], params['ln_f']
    
    # 使用 cache 时的位置编码处理
    if use_cache and kv_cache is not None and kv_cache[0][0] is not None:
        # decode 阶段: 只处理新 token
        current_pos = kv_cache[0][0].shape[0]  # 已缓存的序列长度
        x = wte[inputs] + wpe[current_pos:current_pos + len(inputs)]
    else:
        # prefill 阶段或不使用 cache: 正常处理
        x = wte[inputs] + wpe[range(len(inputs))]  # [n_seq] -> [n_seq, n_embd]
    
    x = torch.Tensor(x)
    
    # forward pass through n_layer transformer blocks
    for layer_idx, block in enumerate(blocks):
        x = transformer_block(x, block, n_head=n_head, layer_idx=layer_idx, use_cache=use_cache)  # [n_seq, n_embd] -> [n_seq, n_embd]

    # projection to vocab
    x = layer_norm(x, ln_f)  # [n_seq, n_embd] -> [n_seq, n_embd]
    return x @ wte.T  # [n_seq, n_embd] -> [n_seq, n_vocab]


def generate(inputs, params, n_head, n_tokens_to_generate):
    from tqdm import tqdm
    global kv_cache
    
    # 初始化 KV cache
    n_layers = len(params['blocks'])
    kv_cache = [[None, None] for _ in range(n_layers)]  # 每层包含 [key_cache, value_cache]
    
    # Prefill: 处理初始 prompt
    logits = gpt2(inputs, params, n_head=n_head, use_cache=True)
    next_id = np.argmax(logits[-1])
    inputs.append(int(next_id))
    
    # Decode: 逐个生成 token
    for _ in tqdm(range(n_tokens_to_generate - 1), "generating"):
        # 只输入最新的 token
        logits = gpt2([inputs[-1]], params, n_head=n_head, use_cache=True)
        next_id = np.argmax(logits[-1])
        inputs.append(int(next_id))
    
    # 清理 cache
    kv_cache = None

    return inputs[len(inputs) - n_tokens_to_generate :]  # only return generated ids

def greedy_speculative_generate(inputs, draft_params, target_params, hparams_draft, hparams_target, n_tokens_to_generate, K):
    
    """
        Task: Load 124M and 1558M models at the same time, use greedy sampling, and complete speculative decoding
    
        Inputs:
            inputs (list): The initial list of token IDs from the prompt.
            draft_params, target_params: Model weights for the draft and target models.
            hparams_draft, hparams_target: Hyperparameters for both models.
            n_tokens_to_generate (int): The number of new tokens to generate.
            K (int): The number of tokens the draft model speculates at each step (e.g., 4).

        Returns:
            list: A list of newly generated token IDs.
            
    """
    generated_ids = []
    current_inputs = list(inputs)

    while len(generated_ids) < n_tokens_to_generate:
        pass

    return generated_ids


def main(prompt: str, n_tokens_to_generate: int = 5, model_size: str = "124M", models_dir: str = "models"):
    from utils import load_encoder_hparams_and_params

    # load encoder, hparams, and params from the released open-ai gpt-2 files
    encoder, hparams, params = load_encoder_hparams_and_params(model_size, models_dir)

    # encode the input string using the BPE tokenizer
    input_ids = encoder.encode(prompt)

    # make sure we are not surpassing the max sequence length of our model
    assert len(input_ids) + n_tokens_to_generate < hparams["n_ctx"]

    # generate output ids
    start = time.time()
    output_ids = generate(input_ids, params, hparams["n_head"], n_tokens_to_generate)
    end = time.time()
    print(f"Time taken to generate {n_tokens_to_generate} tokens: {end - start:.2f}s")

    # decode the ids back into a string
    output_text = encoder.decode(output_ids)
    return output_text


if __name__ == "__main__":
    import fire
    fire.Fire(main)