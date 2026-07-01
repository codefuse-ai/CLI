import argparse
import torch
import os
import json
from tqdm import tqdm
import shortuuid
import time
from datetime import datetime
from typing import Dict, Optional, Sequence, List
import transformers
import re
import numpy as np
from PIL import Image
import math, sys
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria

from llava.constants import IGNORE_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, IMAGE_TOKEN_INDEX
import torch.distributed as dist

abs_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
pre_path = os.path.split(abs_path)[0]
lmms_path = os.path.join(pre_path, 'lmms_eval')
sys.path.insert(0, pre_path)

from lmms_eval import evaluator
from lmms_eval.tasks import TaskManager
from lmms_eval.models import get_model
from lmms_eval.loggers import EvaluationTracker

MODEL_NAME = os.environ.get('MODEL_NAME', '')

from lmms_eval.models import *

class CliArgs:
    pass

def _handle_non_serializable(o):
    if isinstance(o, np.int64) or isinstance(o, np.int32):
        return int(o)
    elif isinstance(o, set):
        return list(o)
    else:
        return str(o)

def eval_model(args):
    task_lists = args.task_list.split(",")
    print("task_lists: ", task_lists)
    # Model
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    # model_name = get_model_name_from_path(model_path)
    # tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, None, model_name, device_map="auto")

    lmm_obj = get_model(args.model_name)(
        pretrained=model_path,
        batch_size=args.batch_size,
        attn_implementation='flash_attention_2',
        device_map="auto",
        )

    # indexes all tasks from the `lmms_eval/tasks` subdirectory.
    # Alternatively, you can set `TaskManager(include_path="path/to/my/custom/task/configs")`
    # to include a set of tasks in a separate directory.
    task_manager = TaskManager(
        include_path="/ossfs/workspace/lmms-eval-main/lmms_eval/tasks/",
    )

    # Setting `task_manager` to the one above is optional and should generally be done
    # if you want to include tasks from paths other than ones in `lmms_eval/tasks`.
    # `simple_evaluate` will instantiate its own task_manager if it is set to None here.

    cli_args_dict = {
        'output_path': args.output_path,
    }
    # 创建对象
    cli_args_obj = CliArgs()

    # 将字典的键值对添加为对象属性
    cli_args_obj.__dict__.update(cli_args_dict)

    evaluation_tracker = EvaluationTracker(output_path=args.output_path)
    results = evaluator.simple_evaluate( # call simple_evaluate
        model=lmm_obj,
        tasks=task_lists,
        num_fewshot=0,
        task_manager=task_manager,
        evaluation_tracker=evaluation_tracker,
        # limit=10,
        cli_args = cli_args_obj,
    )

    # 获取当前的日期和时间
    now_time = datetime.now()

    # 将 datetime 对象转换为字符串
    datetime_str = now_time.strftime("%Y-%m-%d-%H:%M:%S")

    if results is not None:
        if args.log_samples:
            samples = results.pop("samples")
        else:
            samples = None
        dumped = json.dumps(results, indent=4, default=_handle_non_serializable)
        if args.show_config:
            print(dumped)
        
        batch_sizes = ",".join(map(str, results["config"]["batch_sizes"]))

        evaluation_tracker.save_results_aggregated(results=results, samples=samples if args.log_samples else None, datetime_str=datetime_str)

        print(f'Results have saved to {args.output_path}')

        if args.log_samples:
            print("log_samples")
            for task_name, config in results["configs"].items():
                evaluation_tracker.save_results_samples(task_name=task_name, samples=samples[task_name])

        if evaluation_tracker.push_results_to_hub or evaluation_tracker.push_samples_to_hub:
            print("recreate_metadata_card")
            evaluation_tracker.recreate_metadata_card()

        if dist.is_initialized():
            print("dist. is_initialized")
            # 使用 barrier 确保所有进程都到达了这里
            # dist.barrier() 
            # 只让主进程打印信息
            if dist.get_rank() == 0:
                print("All ranks have reached the end of the script. Should exit now.")
            
            # 销毁进程组
            dist.destroy_process_group()
        else:
            print("Script reached the end (non-distributed mode). Should exit now.")

        return results, samples
    return None, None
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model_name", type=str, default="facebook/opt-350m")
    parser.add_argument("--task_list", type=str, default='ai2d')
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--output_path", type=str, default='./projects/vlm/results/')
    parser.add_argument("--log_samples",
    action="store_true",
    default=False,
    help="If True, write out all model outputs and documents for per-sample measurement and post-hoc analysis")
    parser.add_argument(
        "--show_config",
        action="store_true",
        default=False,
        help="If True, shows the the full config of all tasks at the end of the evaluation.",
    )

    args = parser.parse_args()
    print(args)
    _ = eval_model(args)
