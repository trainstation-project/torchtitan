class WeightsCheck:
    def rl10_head_digest(self):
        import hashlib
        model=self.model_runner.get_model()
        return hashlib.sha256(model.lm_head.weight.detach()[:64,:].cpu().float().numpy().tobytes()).hexdigest()

    def rl10_model_digest(self):
        import hashlib
        import torch
        h=hashlib.sha256()
        for name,p in sorted(self.model_runner.get_model().named_parameters()):
            h.update(name.encode())
            h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy())
        return h.hexdigest()
