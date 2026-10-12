import argparse
from pathlib import Path
import shutil


def main(args):
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration
    model=Qwen3_5ForConditionalGeneration.from_pretrained(args.model,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation='sdpa')
    model=PeftModel.from_pretrained(model,args.adapter,local_files_only=True).to('cuda')
    model=model.merge_and_unload()
    model.config.use_cache=True
    model.config.text_config.use_cache=True
    model.eval()
    args.output.mkdir(parents=True,exist_ok=True)
    model.save_pretrained(args.output,safe_serialization=True)
    AutoTokenizer.from_pretrained(args.model,local_files_only=True).save_pretrained(args.output)
    for name in ['preprocessor_config.json','video_preprocessor_config.json']:
        if (args.model/name).exists():shutil.copy2(args.model/name,args.output/name)
    print(f'Merged adapter saved to {args.output}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ['model','adapter','output']:parser.add_argument('--'+name,type=Path,required=True)
    main(parser.parse_args())
