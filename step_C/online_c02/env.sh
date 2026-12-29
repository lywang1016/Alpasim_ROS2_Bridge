# Source from bash. All machine paths, including result and scratch roots, are explicit.
: "${R:?Bridge repository}" "${N:?Official checkout}" "${F:?C01 archive}" "${W:?A01R archive}"
: "${P:?C02 archive}" "${U:?USDZ cache}" "${D:?dedicated scratch}" "${HF_HOME:?existing model cache}"
export R N F W P U D HF_HOME
export C="$R/step_C" A="$R/step_A" Z="$W/analysis_01/reproduce" PY="$N/.venv/bin/python"
export H="$C/offline_c01" L="$C/online_c02"
export G="$D/gate" T="$D/work" O="$D/out" X="$D/cache" K="$D/C02_Online_BEV"
export PYTHONPATH="$R:$L:$H:$H/Trajectory_Score_v1:$A:$Z:$Z/tools"
export PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1 UV_NO_SYNC=1 HF_HUB_OFFLINE=1
export MPLCONFIGDIR="$D/mpl" MPLBACKEND=Agg XDG_CACHE_HOME="$D/xcache"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=4
mkdir -p "$G" "$T" "$O" "$X"
test -x "$PY"

