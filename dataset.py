import torch.utils.data as data
import numpy as np
import torch
from os import listdir
from os.path import join
import re

def is_data_file(filename):
    return filename.endswith(".npy")

def load_data(filepath):
    # memory-map for large arrays; comment out mmap_mode if you prefer normal load
    y = np.load(filepath, mmap_mode="r")
    y = y.astype(np.float32, copy=False)
    return torch.from_numpy(y)

# --- helpers to parse filenames like "Result010500_U_ins.npy" ---
_ts_re = re.compile(r"Result(\d+)")

def parse_timestamp(fname: str):
    """Return integer timestep if present, else None."""
    m = _ts_re.search(fname)
    return int(m.group(1)) if m else None

class DatasetFromFolder(data.Dataset):
    def __init__(self, data_dir_input, data_dir_target, transform=None, allow_nearest_match=False):
        super().__init__()
        # Collect & sort paths
        self.data_filenames_input  = sorted(
            [join(data_dir_input, x) for x in listdir(data_dir_input) if is_data_file(x)]
        )
        self.data_filenames_target = sorted(
            [join(data_dir_target, x) for x in listdir(data_dir_target) if is_data_file(x)]
        )
        self.transform = transform

        # Quick sanity checks
        if len(self.data_filenames_input) == 0:
            raise RuntimeError(f"No .npy inputs found in {data_dir_input}")
        if len(self.data_filenames_target) == 0:
            raise RuntimeError(f"No .npy targets found in {data_dir_target}")

        # Build a map from timestep -> target file(s)
        targets_by_ts = {}
        for p in self.data_filenames_target:
            ts = parse_timestamp(p)
            targets_by_ts.setdefault(ts, []).append(p)

        # Pair inputs to targets
        paired_targets = []
        if len(self.data_filenames_target) == 1:
            # Broadcast the single target to all inputs
            single = self.data_filenames_target[0]
            paired_targets = [single] * len(self.data_filenames_input)
        else:
            # Try to match by exact timestep, optionally nearest
            # Gather available target timesteps for nearest search
            target_ts_sorted = sorted([t for t in targets_by_ts.keys() if t is not None])

            for inp in self.data_filenames_input:
                ts_in = parse_timestamp(inp)
                chosen = None
                if ts_in in targets_by_ts and len(targets_by_ts[ts_in]) > 0:
                    chosen = targets_by_ts[ts_in][0]  # pick first if multiple
                elif allow_nearest_match and ts_in is not None and len(target_ts_sorted) > 0:
                    # nearest target timestep
                    # binary search
                    import bisect
                    i = bisect.bisect_left(target_ts_sorted, ts_in)
                    candidates = []
                    if i < len(target_ts_sorted): candidates.append(target_ts_sorted[i])
                    if i > 0: candidates.append(target_ts_sorted[i-1])
                    # choose the closer
                    nearest = min(candidates, key=lambda t: abs(t - ts_in))
                    chosen = targets_by_ts[nearest][0]
                else:
                    # Fallback: first target (safer than empty, but make this explicit)
                    chosen = self.data_filenames_target[0]

                paired_targets.append(chosen)

        self.data_filenames_target = paired_targets
        # Final guard
        assert len(self.data_filenames_target) == len(self.data_filenames_input), \
            "Input/target pairing failed: lengths differ."

    def __getitem__(self, index):
        inp = load_data(self.data_filenames_input[index])     # (4500, 100, 500)
        tgt = load_data(self.data_filenames_target[index])    # (4500, 100, 500)

        # Add channel/batch dims expected by your model/training loop
        # Current code expects tensors like (1, 4500, 100, 500)
        inp = inp.unsqueeze(0)
        tgt = tgt.unsqueeze(0)

        # Helpful debug prints (you can comment these after first run)
        #print("Final input shape:", inp.shape)
        #print("Final target shape:", tgt.shape)

        # (Optional) Data augmentation hook
        if self.transform:
            inp, tgt = self.transform(inp, tgt)

        return inp, tgt

    def __len__(self):
        return len(self.data_filenames_input)

