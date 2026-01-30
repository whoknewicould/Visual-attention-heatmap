import torch
import numpy as np
import types

class AttentionRollout:
    """
    Attention Rollout implementation for Vision Transformers.
    Specifically tuned for torchvision ViT models.
    """
    def __init__(self, model):
        self.model = model
        self.attentions = []
        self.hooks = []
        
        # Patch and register hooks
        self._patch_and_hook()

    def _patch_and_hook(self):
        for name, module in self.model.named_modules():
            if 'self_attention' in name and isinstance(module, torch.nn.MultiheadAttention):
                # Monkey-patch forward to always return weights
                original_forward = module.forward
                def new_forward(mod_self, query, key, value, *args, **kwargs):
                    kwargs['need_weights'] = True
                    # torchvision calls it with need_weights=False, we override it
                    return original_forward(query, key, value, *args, **kwargs)
                
                module.forward = types.MethodType(new_forward, module)
                
                # Register hook to capture the weights (second element of output)
                self.hooks.append(module.register_forward_hook(self.get_attention))

    def get_attention(self, module, input, output):
        if isinstance(output, tuple) and len(output) > 1:
            attn_weights = output[1]
            if attn_weights is not None:
                self.attentions.append(attn_weights.detach().cpu())

    def __del__(self):
        for hook in self.hooks:
            hook.remove()

    def generate_heatmap(self, input_tensor):
        self.attentions = []
        with torch.no_grad():
            _ = self.model(input_tensor)
        
        if not self.attentions:
            print("Warning: No attention maps captured!")
            return np.zeros((14, 14))

        # Identity matrix for residual connections
        all_attentions = []
        for attn in self.attentions:
            # attn shape: [batch, seq_len, seq_len]
            # torchvision returns averaged weights already if heads > 1
            attn_avg = attn[0]
            
            # Add identity matrix
            I = torch.eye(attn_avg.size(-1))
            a = (attn_avg + I) / 2
            a = a / a.sum(dim=-1, keepdim=True)
            all_attentions.append(a)

        # Rollout multiplication
        res = all_attentions[0]
        for i in range(1, len(all_attentions)):
            res = torch.matmul(all_attentions[i], res)

        # Look at the attention from the [CLS] token (index 0) to all patches
        mask = res[0, 1:]
        
        # Reshape to grid (14x14 for 224x224 input)
        size = int(np.sqrt(mask.size(-1)))
        heatmap = mask.reshape(size, size).numpy()
        
        # Normalize
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-7)
        return heatmap
