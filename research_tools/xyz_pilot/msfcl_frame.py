"""Frame-contained MSFCL with the original V2 parameter shapes and initialization."""
import torch
import torch.nn.functional as F
from .compatibility_v2_model import CompatibilityV2
from .compatibility_model import WIDTH, INNER, HEADS


class FrameMSFCL(CompatibilityV2):
    def temporal(self,x,ids):
        # Second content-dependent same-frame descriptor. Use native UV rather
        # than fictitious time changes; both position columns remain active.
        y,u=torch.meshgrid(torch.arange(18,device=x.device),torch.arange(31,device=x.device),indexing='ij')
        uv=torch.stack((u.flatten()/30,y.flatten()/17),-1)
        state=x+self.time_embed(uv)
        q,k,v=[a.reshape(len(x),558,HEADS,INNER//HEADS).transpose(1,2)
               for a in self.temporal_qkv(self.temporal_norm(state)).chunk(3,-1)]
        msg=F.scaled_dot_product_attention(q,k,v)
        return x+self.temporal_out(msg.transpose(1,2).reshape(len(x),558,INNER))

    def features(self,blocks,noise,ids,references,selected,local=True,relation=True,trace=False):
        finals=[];locals_=[];details=[];descriptors=[]
        # Every round and normalization operates on exactly one frame.
        # Unsupervised context is legal input, but cannot change target outputs.
        for j in selected.tolist():
            final,loc,info=super().features(blocks[j:j+1],noise[j:j+1],ids[j:j+1],
                 references[j:j+1],torch.zeros(1,device=ids.device,dtype=torch.long),
                 local=local,relation=relation,trace=trace and not finals)
            finals.append(final);locals_.append(loc);details.append(info)
            if relation:descriptors.append(info['descriptors'])
        if not relation:
            return torch.cat(finals),torch.cat(locals_),details[0]
        # Pair indices are remapped to the selected frame sequence by the caller.
        info=dict(base=blocks[selected],local_delta=torch.cat([x['local_delta'] for x in details]),
                  relation_delta=torch.cat([x['relation_delta'] for x in details]),
                  evidence=torch.cat([x['evidence'] for x in details]),
                  descriptors=tuple(torch.cat([x[k] for x in descriptors]) for k in range(3)),
                  references=torch.cat([x['references']+i*558 for i,x in enumerate(details)]),
                  confidence=torch.cat([x['confidence'] for x in details]))
        if trace:
            info.update(trace=details[0]['trace'],queries=details[0]['queries'])
        return torch.cat(finals),torch.cat(locals_),info
