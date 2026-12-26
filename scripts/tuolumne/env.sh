# Modules and library paths for Tuolumne. Source this in a login shell before each run.
source /etc/profile.d/z00_lmod.sh
module use /opt/toss/modules/modulefiles
module load rocm/6.3.1 rccl gcc-native/12.1 python/3.11 || return 1

rccl_plugin="/collab/usr/global/tools/rccl/${SYS_TYPE}_cray/rocm-6.3.1/install/lib"
cray_mpich="/opt/cray/pe/mpich/9.0.1/ofi/CRAYCLANG/20.0/lib"
export LD_LIBRARY_PATH="$cray_mpich:$rccl_plugin:$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GLANCED_IO_SITE=tuolumne
