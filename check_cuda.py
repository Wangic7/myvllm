import torch
from torch.nn import functional as F

def main():
    print(f"PyTorch:{torch.__version__}")
    print(f"PyTorch CUDA:{torch.version.cuda}")

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot use CUDA in this environment.")

    device = torch.device("cuda:0")
    dtype = torch.float16
    print(f"GPU:{torch.cuda.get_device_name(device)}")
    print(f"Compute capability:{torch.cuda.get_device_capability(device)}")

    matrix = torch.ones((64,64),device=device,dtype=dtype)
    product = matrix @ matrix
    torch.testing.assert_close(product,torch.full_like(matrix,64))
    print(f"FP16 matmul: OK ({product[0,0].item()})")

    #Shape:[batch,heads,tokens,head_dim]
    query = torch.zeros((1,2,4,32),device=device,dtype=dtype)
    key = torch.zeros_like(query)
    positions = torch.arange(4,device=device,dtype=dtype).view(1,1,4,1)
    value = positions.expand_as(query).contiguous()

    output = F.scaled_dot_product_attention(
        query, key, value, is_causal=True,dropout_p=0.0
    )
    expected = torch.tensor([0.0,0.5,1.0,1.5],device=device,dtype=dtype)
    torch.testing.assert_close(output,expected.view(1,1,4,1).expand_as(query))
    print(f"FP16 causal SDPA: OK ({output[0,0,:,0].tolist()})")

if __name__ == "__main__":
    main()