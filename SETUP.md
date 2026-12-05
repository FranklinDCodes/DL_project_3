# GraphAny baseline: setup

GraphAny is added as a **git submodule** (pinned to a commit on your fork) and run as a
separate baseline in its own conda env. Your repo and GraphAny share no Python imports;
they only share a results folder.

```
your-repo/
  train_gat_reddit2.py
  model.py
  config.yaml
  graphany.env              # GraphAny run settings (dataset, checkpoint, result key)
  Makefile                  # make reproduce
  scripts/
    run_graphany.sh         # runs GraphAny in its conda env, saves log + commit hash
    compare.py              # one table: your GAT vs GraphAny
  third_party/GraphAny/     # submodule -> your fork, pinned
  results/                  # generated (git-ignored)
```

## One-time setup (you, the maintainer)

```bash
# 1. Fork upstream so your Reddit2 changes have somewhere to live
gh repo fork DeepGraphLearning/GraphAny --clone=false

# 2. Add the fork as a submodule
git submodule add https://github.com/<you>/GraphAny.git third_party/GraphAny
git -C third_party/GraphAny remote add upstream https://github.com/DeepGraphLearning/GraphAny.git

# 3. Add the Reddit2 dataset on a branch of the fork
git -C third_party/GraphAny checkout -b reddit2-support
#    edit third_party/GraphAny/graphany/data.py      (add a Reddit2 loader)
#    edit third_party/GraphAny/configs/data.yaml     (add an entry under _dataset_lookup)
#    follow the "custom dataset" steps in GraphAny's README
git -C third_party/GraphAny commit -am "Add Reddit2"
git -C third_party/GraphAny push -u origin reddit2-support    # push BEFORE the next step

# 4. Record the pinned commit in your repo
echo "results/" >> .gitignore
git add .gitmodules third_party/GraphAny .gitignore Makefile graphany.env scripts SETUP.md
git commit -m "Add GraphAny baseline (pinned submodule)"
```

Then set `GRAPHANY_DATASET` in `graphany.env` to the entry you added.

Push the fork branch before committing the submodule pointer. Otherwise anyone who clones
your repo gets "upstream did not contain <sha>" because that commit exists only on your machine.

To update GraphAny later: `git -C third_party/GraphAny checkout <new-sha>`, then commit
the changed `third_party/GraphAny` pointer in your repo.

## Reproducing (anyone who pulls the repo)

```bash
git clone --recurse-submodules https://github.com/<you>/<repo>.git
cd <repo>
# (already cloned without --recurse-submodules?  git submodule update --init --recursive)

# env for your model (however you normally set it up)
pip install -r requirements.txt

# separate env for GraphAny: GPU (CUDA 11.8) or CPU
conda env create -n graphany -f third_party/GraphAny/environment.yaml
#   conda env create -n graphany -f third_party/GraphAny/environment_cpu.yaml

make reproduce        # = make train graphany compare
```

Run the steps separately with `make train`, `make graphany`, `make compare`.

## Notes

- `results/graphany/<timestamp>/meta.json` stores the GraphAny commit and whether the
  submodule had uncommitted changes. `compare.py` warns if it did.
- Check that the comparison is fair before quoting it: both models should evaluate on
  the same Reddit2 test split, and GraphAny's labeled-example setting
  (e.g. `n_per_label_examples`) differs from a GAT trained on the full train mask.
- If you want GraphAny's own metrics in wandb, pass `use_wandb=true` as an extra
  override: `bash scripts/run_graphany.sh graphany.env use_wandb=true`.
