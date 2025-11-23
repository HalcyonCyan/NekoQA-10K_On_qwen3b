import os
import torch
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template


MODEL_DIR = "自己写"  

max_seq_length = 2048
dtype = torch.bfloat16
load_in_4bit = False   

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name     = MODEL_DIR,
    max_seq_length = max_seq_length,
    dtype          = dtype,
    load_in_4bit   = load_in_4bit,
    local_files_only = True,  # 强制只用本地 cache/文件
)

# Qwen2.5 的聊天模板
tokenizer = get_chat_template(tokenizer, chat_template="qwen25")


FastLanguageModel.for_inference(model)

def chat_once(history, user_input,
              max_new_tokens=256,
              temperature=0.7,
              top_p=0.9):
    """
    history: [{"role": "user"/"assistant", "content": "..."}]
    user_input: 当前用户输入
    """
    history = history + [{"role": "user", "content": user_input}]

    inputs = tokenizer.apply_chat_template(
        history,
        tokenize = True,
        add_generation_prompt = True, 
        return_tensors = "pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids = inputs,
            max_new_tokens = max_new_tokens,
            do_sample = True,
            temperature = temperature,
            top_p = top_p,
            pad_token_id = tokenizer.eos_token_id,
        )


    generated_ids = output_ids[0, inputs.shape[1]:]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True)

    history.append({"role": "assistant", "content": answer})
    return history, answer

if __name__ == "__main__":
    history = []
    print("已加载 qwen_neko_outputs，输入 q / quit / exit 退出。")
    while True:
        user_inp = input("你：")
        if user_inp.strip().lower() in ["q", "quit", "exit"]:
            break
        history, reply = chat_once(history, user_inp)
        print("模型：", reply)