#!/bin/bash
# LSF job array for generation/generate_data.py (KEKCC). Array index = job number = seed,
# so each element writes dataset/input_data/cdchits_job<NNNNNN>.csv (settings:
# config/generation.yaml). Submit from the repository root; the log directory must exist
# before submission, LSF does not create it:
#
#   mkdir -p dataset/logs
#   bsub < generation/generate_lsf.sh                    # jobs 1-100, as in the header
#   bsub -J "gen[101-200]" < generation/generate_lsf.sh  # command-line options override the header
#   bsub -J "gen[5,17,42]" < generation/generate_lsf.sh  # rerun failed jobs (same seed, same file)
#
# A job that failed or was killed leaves only <csv>.part; list the jobs to rerun with
#   ls dataset/input_data/*.part
#
# BACKGROUND: "--background" on KEKCC (beam background from simulation.background_files);
# empty for a run without background.

#BSUB -J "gen[1-100]"                 # job array: indices = job numbers
#BSUB -G b2_belle2                    # group for accounting
#BSUB -n 1                            # basf2 runs on one core
#BSUB -q l                            # long queue: 10k events take ~15 min without background, longer with
#BSUB -R "rusage[mem=4096]"           # reserve 4 GB
#BSUB -M 4096                         # memory limit; the job is killed above it
#BSUB -o dataset/logs/gen_%J_%I.out   # %J job ID, %I array index
#BSUB -e dataset/logs/gen_%J_%I.err

BACKGROUND="--background"

source /cvmfs/belle.cern.ch/tools/b2setup release-09-00-20

echo "Job ${LSB_JOBINDEX} (LSF ${LSB_JOBID}) on $(hostname), started $(date)"
basf2 generation/generate_data.py -- --job "${LSB_JOBINDEX}" ${BACKGROUND}
status=$?
echo "Finished $(date) with status ${status}"
exit ${status}
