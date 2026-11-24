import numpy as np 
import torch as T
from cudabonndit.utils.tck_io import Tck
from tqdm import tqdm
import gc

class Tracking:
    def __init__(self, dirGetter, dirSelector, Validator, seeds, outputPath, dirFilter=None, step_size=0.9, min_length=50, max_length=200, batch_size=200000) -> None:
        self.dirGetter = dirGetter
        self.validator = Validator
        self.dirSelector = dirSelector
        self.dirFilter = dirFilter
        
        self.step_size = step_size
        self.min_length = min_length
        self.maxSteps = int(max_length / step_size)
        self.batch_size = batch_size
        # Saving can temporarily allocate large tensors; chunking avoids CUDA OOM for small step sizes.
        self.save_chunk_size = 20000
        
        self.seeds = seeds
        self.writter = Tck(outputPath)
        self.writter.force = True
        self.writter.write()
        
    def _init_batch_seeds(self, i, batch_seeds):
        # Returns starting positions and directions for the current batch
        # positions: shape matched to batch
        # dirs: shape matched to batch
        
        current_batch_size = batch_seeds.shape[0]
        
        if batch_seeds.shape[1] == 6:
            currentDirs = T.as_tensor(batch_seeds[:, 3:], device='cuda')
        else:
            currentDirs = self.dirGetter.init_dirs(batch_seeds[:, :4]).to('cuda')
            
        if i == 1:
            currentDirs *= -1
            
        return currentDirs

    def _save_batch(self, tractogram_batch):
        # tractogram_batch shape: (2, maxSteps, BatchSize, 4) on CUDA

        batch_size = tractogram_batch.shape[2]
        chunk = int(self.save_chunk_size)
        if chunk <= 0:
            chunk = batch_size

        # Process in chunks along streamline dimension to avoid huge temporary allocations.
        for start in range(0, batch_size, chunk):
            end = min(start + chunk, batch_size)

            # 1. Stack Fwd (reversed) and Bwd (skip seed)
            part1 = tractogram_batch[0, :, start:end, :].flip(0)  # Reverse steps for forward part
            part2 = tractogram_batch[1, 1:, start:end, :]         # Backward part (skip seed)

            # Concatenate along step dimension (dim 0) -> (TotalSteps, chunk, 3)
            stacked = T.cat((part1, part2), dim=0)[..., :3]

            # 2. Add separator (Inf)
            separator = T.full((1, stacked.shape[1], 3), float('inf'), device='cuda', dtype=stacked.dtype)
            stacked = T.cat((stacked, separator), dim=0)

            # 3. Flatten to [chunk*TotalSteps, 3]
            stacked = stacked.permute(1, 0, 2)  # (chunk, TotalSteps, 3)
            flat = stacked.reshape(-1, 3)

            # 4. Filter unused zeros (on GPU)
            # Keep separators (Inf) automatically since sum(abs(..)) == Inf.
            valid_mask = T.sum(T.abs(flat), dim=1) > 1e-6
            valid_points = flat[valid_mask]

            # 5. Move COMPRESSED data to CPU
            valid_points_cpu = valid_points.cpu().numpy()

            # 6. CPU-side final formatting
            # Standardize TCK (Inf -> NaN)
            mask_inf = np.isinf(valid_points_cpu[:, 0])
            valid_points_cpu[mask_inf] = np.nan

            # Length Filter
            nan_indices = np.where(np.isnan(valid_points_cpu[:, 0]))[0]
            boundaries = np.hstack([[-1], nan_indices])

            lengths = boundaries[1:] - boundaries[:-1] - 1
            min_points_req = self.min_length / self.step_size

            condition = lengths > min_points_req

            seg_len = boundaries[1:] - boundaries[:-1]
            include_mask = np.repeat(condition, seg_len)

            final_data = valid_points_cpu[include_mask]

            if final_data.size > 0:
                self.writter.append(final_data, None, True)

            # Encourage early release of large temporaries before next chunk.
            del part1, part2, stacked, flat, valid_mask, valid_points

    def create_tractogram(self):
        num_seeds = self.seeds.shape[0]
        
        # Outer Loop: Process in Batches
        # This keeps Memory use Constant regardless of N_Seeds
        with tqdm(total=num_seeds, desc="Tracking") as pbar:
            for start_idx in range(0, num_seeds, self.batch_size):
                end_idx = min(start_idx + self.batch_size, num_seeds)
                current_batch_seeds = self.seeds[start_idx:end_idx]
                current_batch_size = end_idx - start_idx
                
                # Allocation for ONE BATCH only (On GPU)
                batch_tractogram = T.zeros((2, self.maxSteps, current_batch_size, 4), dtype=T.float32, device='cuda')
                batch_tractogram[..., 3] = 1.0
                
                # Run Fwd/Bwd
                for i in range(2):
                    # Reset validator mask for current batch size
                    self.validator.valid = T.ones(current_batch_size, dtype=T.bool, device="cuda")
                    
                    # Init directions/positions
                    batch_tractogram[i, 0, ..., :3] = T.as_tensor(current_batch_seeds[:, :3], device='cuda', dtype=T.float32)
                    currentDirs = self._init_batch_seeds(i, current_batch_seeds)
                    nextDirs = currentDirs.clone()
                    
                    if self.dirFilter is not None:
                        self.dirFilter.reset(currentDirs)

                    # Tracking Step Loop
                    for j in range(1, self.maxSteps):
                        positions = batch_tractogram[i, j - 1, :]
                        
                        # Logic identical to previous, just local vars
                        currentDirs = nextDirs.clone()

                        # Optional hints for direction getters that maintain per-streamline state
                        # (e.g., legacy UKF LowRank) so they can skip terminated streamlines.
                        if hasattr(self.dirGetter, "set_valid_mask"):
                            self.dirGetter.set_valid_mask(self.validator.valid)
                        if hasattr(self.dirGetter, "set_current_dirs"):
                            self.dirGetter.set_current_dirs(currentDirs)

                        nextPossibleDirs = self.dirGetter.get_directions(positions)
                        nextDirs, nrm = self.dirSelector.select(nextPossibleDirs, currentDirs, positions)
                        nextDirs = T.nan_to_num(nextDirs)

                        if self.dirFilter is not None:
                            active = self.validator.valid
                            nextDirs = self.dirFilter.update(nextDirs, active)

                        self.validator.validate(positions, currentDirs, nextDirs, nrm, i+1)
                
                        valid = self.validator.valid
                        
                        # Update batch tractogram
                        step_vec = (nextDirs[valid] * self.step_size)
                        batch_tractogram[i, j, valid, :3] = batch_tractogram[i, j - 1, valid, :3] + step_vec
                        
                        if self.validator.done():
                            break
                
                # Batch Complete: Save immediately and Free Memory
                self._save_batch(batch_tractogram)
                del batch_tractogram, currentDirs, nextDirs
                T.cuda.empty_cache()
                gc.collect()
                pbar.update(current_batch_size)

    def save(self):
        # File is built incrementally, just close it.
        self.writter.close()