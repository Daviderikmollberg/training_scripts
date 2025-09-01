
root=$PWD/train
model_dir=$root/model
mkdir -p $root
log_dir="$root/logs"
mkdir -p $log_dir



curl -LsSf https://astral.sh/uv/install.sh | sh
cd $root
uv venv --python 3.12
. .venv/bin/activate

uv pip install torch==2.5.0+cu124 -f https://download.pytorch.org/whl/torch/
uv pip install k2==1.24.4.dev20241030+cuda12.4.torch2.5.0 -f https://k2-fsa.github.io/k2/cuda.html

cd $root
git clone git@github.com:Daviderikmollberg/lhotse.git
cd lhotse
uv pip install -e .
cd $root
git clone git@github.com:Daviderikmollberg/icefall.git
cd icefall
uv pip install -r requirements.txt

export PYTHONPATH=$root/icefall:$PYTHONPATH

# Test the installation
cd $root/icefall/egs/yesno/ASR
./prepare.sh
export CUDA_VISIBLE_DEVICES=""
./tdnn/train.py
./tdnn/decode.py



# Add the zipformer modules path to PYTHONPATH so that isl_train.py can find them
# Filter out the specific FutureWarning from torch.cuda.amp.autocast
export PYTHONWARNINGS="ignore::FutureWarning:torch.cuda.amp"

# Create logs directory if it doesn't exist

bpe_dir="/home/dem/projects/k2/isl_zipformer/models/bpe/bpe_tiro_2023"
current_date=$(date +"%Y-%m-%d_%H-%M")
export CUDA_VISIBLE_DEVICES="0"
cd $root/icefall/egs/librispeech/ASR/zipformer
ls
./isl_train.py \
  --world-size 1 \
  --num-epochs 4 \
  --start-epoch 1 \
  --use-fp16 1 \
  --exp-dir $model_dir/exp-causal-samromur-all-sets \
  --causal 1 \
  --max-duration 1000 \
  --bpe-model  $bpe_dir/bpe.model \
  --manifest-dir /home/dem/projects/k2/data/manifests \
  --enable-musan 0 \
  --tensorboard 1 \
  --max-duration 140 \
  --samromur-dev 1 2>&1 | tee $log_dir/train_${current_date}.log

#   --use-all-train-data 1 \



# --samromur-train 1 \
# --samromur-dev 1 \
# --samromur-test 1 \
# --malromur-train 1 \
# --spjallromur-l2-train 1 \
# --spjallromur-l2-dev 1 \
# --spjallromur-l2-test 1 \
# --spjallromur-queries-train 1 \
# --spjallromur-queries-dev 1 \
# --spjallromur-queries-test 1 \
# --spjallromur-children-train 1 \
# --spjallromur-children-dev 1 \
# --spjallromur-children-test 1 \
# --althingi-train 1 \
# --althingi-dev 1 \
# --althingi-test 1 \
# --kennsluromur-train 1 \
# --kennsluromur-dev 1 \
# --kennsluromur-test 1 \
# --raddromur-train 1 \
# --icelandic-broadcast-speech-train 1 \
# --ismus-train 1 \
# --ismus-test 1 \
# --ruv-tv-train 1 \
# --ruv-tv-unk-speakers-train 1 \