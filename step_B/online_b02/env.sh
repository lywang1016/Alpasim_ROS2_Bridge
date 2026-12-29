# Source with bash. The caller assigns fresh P and D for an online experiment.
: "${P:?data directory}" "${D:?scratch directory}" "${HF_HOME:?cached snapshot root}"
export P D HF_HOME
export R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
export BASE="${BASE:?archive root}"
export U="${U:?USDZ cache}" N="${N:?official checkout}"
export W="$BASE/A01R_20261225_1025" F="$BASE/C01_20261226_175154"
export BOUT="$BASE/B01_20261227_001003" OLD="$BASE/C02_20261226_192709"
export A="$R/step_A" H="$R/step_C/offline_c01" J="$R/step_C/online_c02"
export Q="$R/step_B/online_b02" L="$R/step_B/cv_b01" C="$R/step_C"
export PY="$N/.venv/bin/python" Z="$W/analysis_01/reproduce"
export G="$D/checks" T="$D/work" O="$D/out" X="$D/cache"
export ZIP="${ZIP:-$HOME/Downloads/B02_Closed_Loop.zip}" K="$D/B02_Closed_Loop"
export PYTHONPATH="$R:$J:$H:$H/Trajectory_Score_v1:$A:$Z:$Z/tools"
export PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1 UV_NO_SYNC=1 HF_HUB_OFFLINE=1
export GIT_OPTIONAL_LOCKS=0 MPLCONFIGDIR="$D/mpl" MPLBACKEND=Agg XDG_CACHE_HOME="$D/xcache"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=4
test -x "$PY"
mkdir -p "$G/history" "$T" "$O" "$X"
