from weakref import ref
import torch as T
from cudabonndit.models.LowRank import LowRankModel
from cudabonndit.utils import tensor as bdt
mult = T.tensor(bdt.MULTIPLIER[4], device='cuda')**0.5
class DirectionGetter:
    def __init__(self, regularized_model, ref):
        pass
    
    def get_directions(self, fodfs):
        pass
    
class DirectionGetterLowRank(DirectionGetter):
    def __init__(self, model, data):
        self.model = LowRankModel([15, 1000, 1000, 1000, 1000, 9], 0.01)
        self.model.load_state_dict(T.load(model))
        self.model.eval()
        self.model.cuda()
        self.data = data 
    
    @T.no_grad()
    def get_directions(self, position):
        fodfs = self.data(position).to(dtype=T.float32, device='cuda')
        #l = T.norm(mult * fodfs, dim=-1)
        #fodfs /= l[:, None]
        output =  self.model(fodfs)
        #output *= l[:, None]
        output[T.norm(fodfs, dim=-1) == 0] = 0
        return output

    @T.no_grad()
    def init_dirs(self, seeds):
        output = self.get_directions(seeds)
        nrm = T.stack(
            [
                T.norm(output[:, 0:3], dim=-1),
                T.norm(output[:, 3:6], dim=-1),
                T.norm(output[:, 6:9], dim=-1),
            ],
            dim=-1,
        )
        idx = T.argmax(nrm, dim=-1)
        ret = T.zeros((output.shape[0], 3), dtype=T.float32, device='cuda')
        for i in range(3):
            sel = idx == i
            if sel.any():
                ret[sel] = output[sel, i * 3 : (i + 1) * 3]
        ret = T.nan_to_num(ret)
        den = T.norm(ret, dim=-1, keepdim=True)
        ret = T.where(den > 0, ret / den, ret)
        return ret
    
    ## TODO this has to be implemented!
  #  def nnls(self, position, dirs):
  #      """Takes the position and the directions and returns the nnls solution of the directions at the position.

  #      Args:
  #          position (pytorch array): n x 3 array of positions in index space
  #          dirs (pytorch array): n x 3 array of directions

  #     """
  #      fodfs = self.dataInterpolator(position)
  #      fodfs = T.tensor(fodfs.get(), dtype=T.float32).to('cuda')
  #      output = self.model(fodfs)
  #      output[T.norm(fodfs, dim=-1) == 0] = 0
  #      return T.nnls(output, dirs)
    
class DirectionGetterLowRankReg(DirectionGetterLowRank):
    def __init__(self, regularized_model, ref, model, data):
        super().__init__(model, data)
        self.regModel = LowRankModel([18, 1000, 1000, 1000, 9], 0.1)
        self.regModel.load_state_dict(T.load(regularized_model))
        self.regModel.cuda()
        self.regModel.eval()
        self.ref = ref
    
    @T.no_grad()
    def get_directions(self, position):
        ## If a reference direction is available, use it and use regularized model, else use the model
        fodfs = self.data(position).to(dtype=T.float32, device='cuda')
        refs = self.ref(position).to(dtype=T.float32, device='cuda')
        where = T.norm(refs, dim=-1) < 0.1
        refs = T.where(where[:, None], T.zeros_like(refs), refs)
        refs_den = T.norm(refs, dim=-1, keepdim=True)
        refs = T.where(refs_den > 0, refs / refs_den, refs)
        refs = T.nan_to_num(refs)
        fodfs_merged = T.hstack([fodfs[~where], refs[~where]])
        ## TODO Just works with rank 3
        output = T.zeros((fodfs.shape[0], 9), dtype=T.float32).to('cuda') 
        output[~where] =  self.regModel(fodfs_merged)
        output[where] = self.model(fodfs[where])
      #  output = self.model(fodfs)
        output[T.norm(fodfs, dim=-1) == 0] = 0
        return output
    
    def init_dirs(self, seeds):
        """Takes seeds, interopolates the reference directions, if no reference direction is available, uses 
        largest direction of the fodf as reference direction.

        Args:
            seeds (pytorch array): n x 3 array of seeds in index space
        """
        current_ref = self.ref(seeds[:, :4]).to(dtype=T.float32, device='cuda')
        where_ref = T.norm(current_ref, dim=-1) > 0
        where_ref_cpu = where_ref.detach().cpu().numpy().astype(bool)
        ret_vals = T.zeros((seeds.shape[0], 3), dtype=T.float32, device='cuda')
        if where_ref.any():
            den = T.norm(current_ref[where_ref], dim=-1, keepdim=True)
            ret_vals[where_ref] = T.where(den > 0, current_ref[where_ref] / den, current_ref[where_ref])
        if (~where_ref).any():
            missing = super().init_dirs(seeds[~where_ref_cpu])
            ret_vals[~where_ref] = missing
        return T.nan_to_num(ret_vals)