import json
import os

MODEL_BASE = "Efficient-Large-Model/NVILA-Lite-8B"
VERSION = "lite"

TASK = "youcook2-ft"
VAL_TASK = "lmms-youcook2_val-8"
log_dir = "./srun_logs"

VT_LR = "1e-4"
LLM_LR = "1e-5"
RANKS = 16
EPOCH = 1
RANK = 32
suffix = "test_v5"

print("Running Finetuning on Model Base: " + str(MODEL_BASE))
print("Nvila Variant: " + str(VERSION) + "")

GROUP_SUFFIX = "ft_lora_v5"

id_names = {}

# id_names['ft_ft']="s3-"+str(TASK)+"_fft_vt_"+str(VT_LR)+"_llm_"+str(LLM_LR)+"_"+str(EPOCH)+"epoch_"+str(VERSION)+"_"+str(suffix)+""
# id_names['ft_lora']="s3-"+str(TASK)+"_fft_vt_"+str(VT_LR)+"_lora_llm_"+str(LLM_LR)+"_"+str(EPOCH)+"epoch_rank_"+str(RANK)+"_"+str(VERSION)+"_"+str(suffix)+""
# id_names['ft_f']="s3-"+str(TASK)+"_ft_vt_"+str(VT_LR)+"_"+str(EPOCH)+"epoch_"+str(VERSION)+"_"+str(suffix)+""
# id_names['ln_f']="s3-"+str(TASK)+"_ln_vt_"+str(VT_LR)+"_"+str(EPOCH)+"epoch_"+str(VERSION)+"_"+str(suffix)+""
# id_names['ln_lora']="s3-"+str(TASK)+"_ln_vt_"+str(VT_LR)+"_lora_llm_"+str(LLM_LR)+"_"+str(EPOCH)+"epoch_rank_"+str(RANK)+"_"+str(VERSION)+"_"+str(suffix)+""
# id_names['ln_qlora']="s3-"+str(TASK)+"_ln_vt_"+str(VT_LR)+"_lora_llm_nf4_"+str(LLM_LR)+"_"+str(EPOCH)+"epoch_rank_"+str(RANK)+"_"+str(VERSION)+"_"+str(suffix)+""
# id_names['lora_lora']="s3-"+str(TASK)+"_lora_vt_"+str(VT_LR)+"_llm_"+str(LLM_LR)+"_"+str(EPOCH)+"epoch_rank_"+str(RANK)+"_"+str(VERSION)+"_"+str(suffix)+""
# id_names['lora_qlora']="s3-"+str(TASK)+"_lora_vt_"+str(VT_LR)+"_llm_nf4_"+str(LLM_LR)+"_"+str(EPOCH)+"epoch_rank_"+str(RANK)+"_"+str(VERSION)+"_"+str(suffix)+""
# id_names['f_lora']="s3-"+str(TASK)+"_lora_llm_"+str(LLM_LR)+"_"+str(EPOCH)+"epoch_rank_"+str(RANK)+"_"+str(VERSION)+"_"+str(suffix)+""
# id_names['f_qlora']="s3-"+str(TASK)+"_lora_llm_nf4_"+str(LLM_LR)+"_"+str(EPOCH)+"epoch_rank_"+str(RANK)+"_"+str(VERSION)+"_"+str(suffix)+""

# id_names['ft_ft']="s3-"+str(TASK)+"_fft_vt_"+str(VT_LR)+"_llm_"+str(LLM_LR)+"_"+str(EPOCH)+"epoch_"+str(VERSION)+"_"+str(suffix)+""
# id_names['ft_lora']="s3-"+str(TASK)+"_fft_vt_"+str(VT_LR)+"_lora_llm_"+str(LLM_LR)+"_"+str(EPOCH)+"epoch_rank_"+str(RANK)+"_"+str(VERSION)+"_"+str(suffix)+""
# id_names['ft_f']="s3-"+str(TASK)+"_ft_vt_"+str(VT_LR)+"_"+str(EPOCH)+"epoch_"+str(VERSION)+"_"+str(suffix)+""
# id_names['ln_f']="s3-"+str(TASK)+"_ln_vt_"+str(VT_LR)+"_"+str(EPOCH)+"epoch_"+str(VERSION)+"_"+str(suffix)+""
# id_names['ln_lora']="s3-"+str(TASK)+"_ln_vt_"+str(VT_LR)+"_lora_llm_"+str(LLM_LR)+"_"+str(EPOCH)+"epoch_rank_"+str(RANK)+"_"+str(VERSION)+"_"+str(suffix)+""
# id_names['ln_qlora']="s3-"+str(TASK)+"_ln_vt_"+str(VT_LR)+"_lora_llm_nf4_"+str(LLM_LR)+"_"+str(EPOCH)+"epoch_rank_"+str(RANK)+"_"+str(VERSION)+"_"+str(suffix)+""
# id_names['lora_lora']="s3-"+str(TASK)+"_lora_vt_"+str(VT_LR)+"_llm_"+str(LLM_LR)+"_"+str(EPOCH)+"epoch_rank_"+str(RANK)+"_"+str(VERSION)+"_"+str(suffix)+""
# id_names['lora_qlora']="s3-"+str(TASK)+"_lora_vt_"+str(VT_LR)+"_llm_nf4_"+str(LLM_LR)+"_"+str(EPOCH)+"epoch_rank_"+str(RANK)+"_"+str(VERSION)+"_"+str(suffix)+""
# id_names['f_lora']="s3-"+str(TASK)+"_lora_llm_"+str(LLM_LR)+"_"+str(EPOCH)+"epoch_rank_"+str(RANK)+"_"+str(VERSION)+"_"+str(suffix)+""
# id_names['f_qlora']="s3-"+str(TASK)+"_lora_llm_nf4_"+str(LLM_LR)+"_"+str(EPOCH)+"epoch_rank_"+str(RANK)+"_"+str(VERSION)+"_"+str(suffix)+""


eval_path = "./runs/eval/"

for strategy in id_names.keys():
    strategy_id = id_names[strategy]
    file_name = eval_path + strategy_id + "/" + VAL_TASK + "/results.json"
    print(file_name)
    try:
        with open(file_name) as file:
            data = json.load(file)
            print("Loaded Data for: ", strategy)
            print(data["results"])
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Can't find results for: ", strategy)
