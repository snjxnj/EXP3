import time
import argparse
import random
import warnings
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import *
from trainer.trainer_utils import setup_seed, get_model_params
warnings.filterwarnings('ignore')


def init_model(args):
    tokenizer = AutoTokenizer.from_pretrained(args.load_from)
    if 'model' in args.load_from:
        model = MiniMindForCausalLM(MiniMindConfig(
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_hidden_layers,
            use_moe=bool(args.use_moe),
            inference_rope_scaling=args.inference_rope_scaling
        ))
        moe_suffix = '_moe' if args.use_moe else ''
        ckp = f'./{args.save_dir}/{args.weight}_{args.hidden_size}{moe_suffix}.pth'
        model.load_state_dict(torch.load(ckp, map_location=args.device), strict=True)
        if args.lora_weight != 'None':
            apply_lora(model)
            load_lora(model, f'./{args.save_dir}/{args.lora_weight}_{args.hidden_size}.pth')
    else:
        model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)

    get_model_params(model, model.config)

    # GPU 推理用 half；CPU 上保持 float，避免半精度在 CPU 上不稳定。
    if str(args.device).startswith('cuda'):
        model = model.half()
    else:
        model = model.float()

    return model.eval().to(args.device), tokenizer


def _to_device_inputs(inputs, device):
    """把 tokenizer / chat_template 得到的输入统一转到指定设备。"""
    if hasattr(inputs, 'to') and not isinstance(inputs, torch.Tensor):
        # BatchEncoding 支持 .to(device)
        try:
            return inputs.to(device)
        except Exception:
            pass

    if isinstance(inputs, dict):
        return {k: (v.to(device) if hasattr(v, 'to') else v) for k, v in inputs.items()}

    if isinstance(inputs, torch.Tensor):
        input_ids = inputs
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        input_ids = input_ids.to(device)
        return {
            'input_ids': input_ids,
            'attention_mask': torch.ones_like(input_ids, device=device)
        }

    if isinstance(inputs, (list, tuple)):
        input_ids = torch.tensor(inputs, dtype=torch.long)
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        input_ids = input_ids.to(device)
        return {
            'input_ids': input_ids,
            'attention_mask': torch.ones_like(input_ids, device=device)
        }

    raise TypeError(f'Unsupported input type: {type(inputs)}')


def build_inputs(tokenizer, conversation, prompt, args):
    """
    构造模型输入。

    修复点：
    原代码先 apply_chat_template(tokenize=False) 得到 inputs，
    再 tokenizer(inputs, ...) 二次编码；当 apply_chat_template 返回的不是 str 时，
    会触发：TypeError: TextEncodeInput must be Union[...]

    这里优先让 apply_chat_template 直接 tokenize=True 输出 token ids，
    从而避免二次编码导致的类型错误。
    """
    if 'pretrain' in args.weight:
        inputs_text = (tokenizer.bos_token or '') + prompt
        return tokenizer(inputs_text, return_tensors='pt', truncation=True).to(args.device)

    # 优先：chat_template 直接输出 token ids / tensor
    try:
        encoded = tokenizer.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors='pt',
            open_thinking=bool(args.open_thinking)
        )
        inputs = _to_device_inputs(encoded, args.device)
    except TypeError:
        # 兼容部分 tokenizer：如果不支持 tokenize=True + return_tensors，则退回文本模板。
        inputs_text = tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True,
            open_thinking=bool(args.open_thinking)
        )
        if not isinstance(inputs_text, str):
            # 理论上 tokenize=False 应返回 str；如果不是，强制转字符串，避免 tokenizer 报类型错误。
            print(f'WARNING: apply_chat_template(tokenize=False) returned {type(inputs_text)}, converted to str.')
            inputs_text = str(inputs_text)
        inputs = tokenizer(inputs_text, return_tensors='pt', truncation=True).to(args.device)

    if 'attention_mask' not in inputs:
        inputs['attention_mask'] = torch.ones_like(inputs['input_ids'], device=args.device)

    return inputs


def main():
    parser = argparse.ArgumentParser(description="MiniMind模型推理与对话")
    parser.add_argument('--load_from', default='model', type=str, help="模型加载路径（model=原生torch权重，其他路径=transformers格式）")
    parser.add_argument('--save_dir', default='out', type=str, help="模型权重目录")
    parser.add_argument('--weight', default='full_sft', type=str, help="权重名称前缀（pretrain, full_sft, rlhf, reason, ppo_actor, grpo, spo）")
    parser.add_argument('--lora_weight', default='None', type=str, help="LoRA权重名称（None表示不使用，可选：lora_identity, lora_medical）")
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument('--inference_rope_scaling', default=False, action='store_true', help="启用RoPE位置编码外推（4倍，仅解决位置编码问题）")
    parser.add_argument('--max_new_tokens', default=8192, type=int, help="最大生成长度（注意：并非模型实际长文本能力）")
    parser.add_argument('--temperature', default=0.85, type=float, help="生成温度，控制随机性（0-1，越大越随机）")
    parser.add_argument('--top_p', default=0.95, type=float, help="nucleus采样阈值（0-1）")
    parser.add_argument('--open_thinking', default=0, type=int, help="是否开启自适应思考（0=否，1=是）")
    parser.add_argument('--historys', default=0, type=int, help="携带历史对话轮数（需为偶数，0表示不携带历史）")
    parser.add_argument('--show_speed', default=1, type=int, help="显示decode速度（tokens/s）")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str, help="运行设备")
    args = parser.parse_args()

    prompts = [
        '你有什么特长？',
        '为什么天空是蓝色的',
        '请用Python写一个计算斐波那契数列的函数',
        '解释一下"光合作用"的基本过程',
        '如果明天下雨，我应该如何出门',
        '比较一下猫和狗作为宠物的优缺点',
        '解释什么是机器学习',
        '推荐一些中国的美食'
    ]

    conversation = []
    model, tokenizer = init_model(args)
    input_mode = int(input('[0] 自动测试\n[1] 手动输入\n'))
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    prompt_iter = prompts if input_mode == 0 else iter(lambda: input('💬: '), '')
    for prompt in prompt_iter:
        setup_seed(random.randint(0, 31415926))
        if input_mode == 0:
            print(f'💬: {prompt}')

        conversation = conversation[-args.historys:] if args.historys else []
        conversation.append({"role": "user", "content": prompt})
        inputs = build_inputs(tokenizer, conversation, prompt, args)

        print('🧠: ', end='')
        st = time.time()
        generated_ids = model.generate(
            inputs=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            max_new_tokens=args.max_new_tokens, do_sample=True, streamer=streamer,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            top_p=args.top_p, temperature=args.temperature, repetition_penalty=1
        )
        response = tokenizer.decode(generated_ids[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
        conversation.append({"role": "assistant", "content": response})
        gen_tokens = len(generated_ids[0]) - len(inputs["input_ids"][0])
        print(f'\n[Speed]: {gen_tokens / (time.time() - st):.2f} tokens/s\n\n') if args.show_speed else print('\n\n')


if __name__ == "__main__":
    main()
