#!/bin/bash
# The learning runs' own clone and venv, pinned (as metaworld-mjx's): the
# package checked out at COMMIT (detached) in DIR, its lock synced with the
# dev, cuda and playground groups, plus Ajax installed from git at AJAX (not
# editable: no later checkout reaches the runs). Ajax's gymnax caps jax below
# 0.12 and gymnasium below 1.4, so those two (and jax's CUDA plugin) leave the
# lock: the venv runs jax 0.11.2 and gymnasium 1.3.0 where the lock has
# 0.12.2 and 1.4.0. Every package that decides physics or the oracle
# (mujoco, mujoco-mjx, warp-lang, gymnasium-robotics, numpy) stays at the
# lock's version, as a constraint. tools/curves.py records the versions it ran
# on in every row. Run the venv's python directly: `uv run` there would sync
# jax back to the lock.
#
# REPO, the clone's source, defaults to GitHub; a git bundle of the commit
# serves as well.
#
#   UV=uv REPO=... tools/curves_venv.sh COMMIT DIR [AJAX]
set -euo pipefail
commit=$1 dir=$2 ajax=${3:-4fad023d1927261db12ae5bf5d0a40719cc0caba}
uv=${UV:-uv} repo=${REPO:-https://github.com/YannBerthelot/AdroitHand-mjx.git}
[ -e "$dir" ] && { echo "$dir exists: a pinned clone is made once"; exit 1; }
git clone -q "$repo" "$dir"
git -C "$dir" checkout -q --detach "$commit"
cd "$dir"
"$uv" sync -q --frozen --group cuda --group playground
py=.venv/bin/python pins=.venv/lock-pins.txt
"$uv" pip freeze --python $py | grep -iE \
    "^(mujoco|mujoco-mjx|warp-lang|gymnasium-robotics|numpy|flax|brax|playground|ml-collections|orbax-checkpoint)==" > $pins
"$uv" pip install -q --python $py -c $pins \
    "ajax-rl @ git+https://github.com/YannBerthelot/Ajax.git@$ajax"
jax=$($py -c "from importlib.metadata import version; print(version('jax'))")
"$uv" pip install -q --python $py -c $pins "jax[cuda12]==$jax"
"$uv" pip freeze --python $py | grep -iE "^(jax|jaxlib|gymnasium|gymnasium-robotics|gymnax|ajax-rl|mujoco|warp-lang)[ =@]"
$py -c "import ajax, adroithand_mjx, mujoco_playground; print(adroithand_mjx.__file__)"
[ -z "$(git status --porcelain)" ] || { git status --porcelain; exit 1; }
echo "pinned: $(git rev-parse HEAD) in $dir"
