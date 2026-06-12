# Find conda executable if not in PATH
if ! command -v conda &> /dev/null; then
    for path in "/opt/miniforge3/bin/conda" "/opt/anaconda3/bin/conda" "/opt/miniconda3/bin/conda" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" "$HOME/miniforge3/bin/conda"; do
        if [ -x "$path" ]; then
            CONDA_PATH="$path"
            break
        fi
    done
else
    CONDA_PATH="conda"
fi

if [ -z "$CONDA_PATH" ]; then
    echo "Error: conda not found" >&2
    exit 1
fi

# Activate conda in the shell
eval "$($CONDA_PATH shell.bash hook)"

# Create and activate the new conda environment
conda activate trellis2

# Set the HF model cache directory
export HF_HOME="models"

# Work-around for PTXAS bug
PTXAS_PATH="$(which ptxas)"
if [ -z "$PTXAS_PATH" ] && [ -x "/usr/local/cuda/bin/ptxas" ]; then
    PTXAS_PATH="/usr/local/cuda/bin/ptxas"
fi
if [ -n "$PTXAS_PATH" ]; then
    export TRITON_PTXAS_PATH="$PTXAS_PATH"
fi

# Log in to HuggingFace if required to download the models
DIR="$PWD/models/hub"
ls "$DIR/models--briaai--RMBG-2.0" \
   "$DIR/models--facebook--dinov3-vitl16-pretrain-lvd1689m" \
   >/dev/null 2>&1 || \
   hf auth login

# Start the application
python3 app.py