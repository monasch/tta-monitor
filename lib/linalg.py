import sys
import pdb
sys.path.append('./')

import torch



def sherman_morrison(A, B, diag=False, eps=1e-12):
    if diag:
        A_inv = 1 / torch.clamp_min_(A, eps)
    else: 
        A_inv = inverse_with_cholesky(A)

    g = torch.diagonal(mm_md(B, A_inv, diag=diag), dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    mat_mult = mm_md(mm_dm(A_inv, B, diag=diag), A_inv, diag=diag)
    
    if diag: 
        A_inv = torch.diag_embed(A_inv.squeeze(-1), dim1=-2, dim2=-1)
    #pdb.set_trace()
    inv_sm = A_inv - mat_mult / torch.clamp_min_(1 + g, eps)

    return inv_sm

def mm_md(M, D, diag=False):
    if diag: 
        assert M.shape[:-1] == D.shape[:-1], f'M.shape={M.shape} D.shape={D.shape}'
        assert D.shape[-1] == 1, f'D.shape={D.shape}'
        A = torch.matmul(M, embed_diagonal(D))
        #A = M * D#.unsqueeze(-1)
    else:
        assert M.shape == D.shape, f'M.shape={M.shape} D.shape={D.shape}'
        A = torch.matmul(M, D)
    return A

def mm_dm(D, M, diag=False):
    if diag: 
        assert M.shape[:-1] == D.shape[:-1], f'M.shape={M.shape} D.shape={D.shape}'
        assert D.shape[-1] == 1, f'D.shape={D.shape}'
        #A = D * M
        A = torch.matmul(embed_diagonal(D), M)

    else:
        assert M.shape == D.shape, f'M.shape={M.shape} D.shape={D.shape}'
        A = torch.matmul(D, M)
    return A

def mv_dv(D, v, diag=False):
    if diag: 
        a = D * v
    else:
        a = torch.matmul(D, v)
    return a

def mv_vd(v, D, diag=False):
    if diag: 
        a = v * D
    else:
        a = torch.matmul(v, D)
    return a

def extract_diagonal(M):
    assert M.shape[-1] == M.shape[-1], f'M.shape={M.shape}'
    return torch.diagonal(M, dim1=-2, dim2=-1).unsqueeze(-1)

def embed_diagonal(m):
    assert m.shape[-1] == 1, f'm.shape={m.shape}'
    return torch.diag_embed(m.squeeze(-1), dim1=-2, dim2=-1)

def ensure_symmetry(A, reg_covar=0, diag=False, device=torch.device('cuda')):
    if diag: 
        return A
    else:
        A = (A + torch.transpose(A, -1, -2)) / 2
        diagonal_e = reg_covar * torch.eye(A.shape[-1], device=device)
        A += diagonal_e
        return A

def regularize(A, diag=False, regularization=None, jitter=0):
    if diag: 
        return A
    else:
        if regularization == 'symmetry':
            A = (A + torch.transpose(A, -1, -2)) / 2
            A += jitter * torch.eye(A.shape[-1], device=A.device, dtype=A.dtype)
        elif regularization == 'jitter':
            A += jitter * torch.eye(A.shape[-1], device=A.device, dtype=A.dtype)

       # elif regularization is None:
       #     return A
        
        return A


def is_pos_def(matrix, diag=False):
    if diag and matrix.shape[-1] != matrix.shape[-2]:
        return torch.all(matrix > 0)
    
    else: 
        eigenvalues, _ = torch.linalg.eig(matrix)
        real_parts = eigenvalues.real
        return torch.all(real_parts > 0)


def inverse_with_cholesky(matrix, matrix_structure='full', dtype=torch.float64, return_full=False, device=torch.device('cuda'), jitter=1e-5):
    D = matrix.shape[-2]
    #matrix = matrix.float()
    if matrix_structure == 'full':
        matrix += jitter * torch.eye(D, device=device, dtype=dtype)
        L = torch.linalg.cholesky(matrix)
        matrix_inv = torch.cholesky_inverse(L)
        #matrix_inv + 1e-5 * torch.eye(D, device=device)
    
    elif matrix_structure == 'diagonal':
        assert matrix.shape[-1] == 1 , f'expected last dimension to be 1 but got {matrix.shape[-1]}'
        matrix_inv = 1.0 / (matrix + jitter)
        
        if return_full: 
            matrix_inv = torch.diag_embed(matrix_inv)

    return matrix_inv.to(dtype)

def initialize_covariance(*args):
    # Random symmetric matrix
    A = torch.randn(*args)
    symmetric_matrix = A @ torch.transpose(A, -1, -2)

    # Get the dimension for the identity matrix
    D = args[-1]

    # Add a small constant to the diagonal for numerical stability
    small_constant = 1e-6
    covariance_matrix = symmetric_matrix + small_constant * torch.eye(D)
    return covariance_matrix



def create_identity(*dims):
    # Extract the last dimension D
    D = dims[-1]
    # Create a DxD identity matrix
    identity = torch.eye(D, D)
    # Create a tensor of ones with the desired shape except the last two dimensions
    ones_shape = dims[:-2] + (1, 1)
    ones = torch.ones(*ones_shape)
    # Broadcast multiply to get the identity matrices across all dimensions
    multi_dim_identity = ones * identity
    return multi_dim_identity

def normalize(c, dim): 
    c_sum = c.sum(dim=dim, keepdim=True)
    c_sum[c_sum == 0.] = 1
    return c / c_sum

def outer_product(x, diag=False):
    if diag: 
        out = x * x 
    else:
        out = torch.matmul(x, torch.transpose(x, -1, -2))
    return out