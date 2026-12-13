"""In-allocation startup guards and step-indexed training RNG."""
import hashlib,json,random
from collections import Counter
class AlignmentHealth:
    @staticmethod
    def build(root):
        import torch
        import numpy as np
        from lightning.pytorch.callbacks import Callback
        class Health(Callback):
            def __init__(self):
                super().__init__();self.counts=Counter();self.proposed=Counter();self.first=None
            def on_train_start(self,trainer,pl_module):
                selected={n:p for n,p in pl_module.named_parameters() if p.requires_grad}
                if len(selected)!=45 or sum(p.numel() for p in selected.values())!=141255168 or any(p.dtype!=torch.float32 for p in selected.values()):
                    raise RuntimeError('Last-1 trainable contract drift')
                keys=hashlib.sha256('\n'.join(sorted(selected)).encode()).hexdigest()
                if keys!='b628108cb91afc9eb570235952f9cdf670bdc73f6135e0c146f44f7b69f4a134':raise RuntimeError('Trainable keys drift')
                if not pl_module.model.async_train:raise RuntimeError('Async disabled')
                print('STARTUP_LAST1_CONTRACT=PASS',flush=True)
            def on_train_batch_start(self,trainer,pl_module,batch,batch_idx):
                # One optimizer update per batch; independent of preceding RNG consumption.
                seed=202612060000+int(trainer.global_step)
                random.seed(seed);np.random.seed(seed%(2**32));torch.manual_seed(seed)
            def on_before_optimizer_step(self,trainer,pl_module,optimizer):
                step=int(trainer.global_step)
                if step<64 or step%1000==0:
                    p=[x for x in pl_module.parameters() if x.requires_grad]
                    if not any(x.grad is not None for x in p):raise RuntimeError('No trainable gradients')
                    if not bool(torch.stack([torch.isfinite(x.grad).all() for x in p if x.grad is not None]).all()):raise RuntimeError('Nonfinite gradient')
                    if step==0:
                        # Track a small FP32 slice from a tensor with nonzero gradient.
                        for x in p:
                            if x.grad is None:continue
                            flat=x.grad.detach().reshape(-1); i=int(flat.abs().argmax())
                            if float(flat[i].abs())>0:
                                self.first=(x,i,x.detach().reshape(-1)[i].clone());break
                        if self.first is None:raise RuntimeError('All trainable gradients zero')
            def on_train_batch_end(self,trainer,pl_module,outputs,batch,batch_idx):
                step=int(trainer.global_step)
                loss=outputs.get('loss') if isinstance(outputs,dict) else outputs
                if loss is None or not bool(torch.isfinite(loss.detach()).all()):raise RuntimeError('Missing or nonfinite training loss')
                self.counts[int(pl_module.model._alignment_effective_prefix)]+=1
                self.proposed[int(pl_module.model._alignment_proposed_prefix)]+=1
                if step==1 and self.first is not None:
                    x,i,old=self.first
                    if torch.equal(x.detach().reshape(-1)[i],old):raise RuntimeError('First update witness unchanged')
                    self.first=None;print('STARTUP_REAL_OPTIMIZER_UPDATE=PASS',flush=True)
                if step==64 or step%2000==0:
                    print('PREFIX_HEALTH='+json.dumps(dict(step=step,effective=dict(self.counts),proposed=dict(self.proposed),gpu_peak_gib=torch.cuda.max_memory_allocated()/2**30),sort_keys=True),flush=True)
                    if step==64:
                        if not self.counts[0] or not sum(n for k,n in self.counts.items() if k>0):raise RuntimeError('Both prefix modes not exercised')
                        print('IN_ALLOCATION_STARTUP_CHECKS=PASS',flush=True)
            def on_save_checkpoint(self,trainer,pl_module,checkpoint):
                checkpoint['xr1_alignment_training']={'recipe_sha256':hashlib.sha256((root/'alignment_recipe.json').read_bytes()).hexdigest(),'effective_config_sha256':hashlib.sha256((root/'effective_model_data_config.json').read_bytes()).hexdigest(),'step_indexed_seed_base':202612060000,'prefix_counts':dict(self.counts),'proposed_prefix_counts':dict(self.proposed),'resume_bitwise_qualified':False}
        return Health()
