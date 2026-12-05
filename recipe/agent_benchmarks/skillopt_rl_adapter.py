import json
from pathlib import Path
import re
import subprocess
import tempfile

from recipe.agent_benchmarks.run_suite import read
from recipe.officeqa.grpo_adapter import parse_call
from recipe.officeqa.vendor.skillopt import offline, tool_runtime
from recipe.officeqa.vendor.skillopt.evaluator import evaluate


def load_training_rows(config):
    with Path(config['train']).open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    env = config['environment_config']
    catalog = read(Path(env['catalog_path']))
    if (set(catalog) != set(config['training_task_ids'])
            or set(catalog) & set(config['test_task_ids'])):
        raise ValueError('Training catalog includes held-out identities')
    if len(rows) != len(catalog) or {r['task_id'] for r in rows} != set(catalog):
        raise ValueError('RL must contain exactly the merged training identities')
    benchmark = env.get('benchmark')
    for row in rows:
        allowed = {'task_id', 'prompt', 'images'} if 'images' in row else {'task_id', 'prompt'}
        if set(row) != allowed or row['prompt'] != catalog[row['task_id']]['prompt']:
            raise ValueError('Training rows differ from private training catalog')
        if benchmark == 'docvqa' and 'images' not in row:
            import io, math
            from PIL import Image
            file_path = Path(catalog[row['task_id']]['image_path'])
            with Image.open(file_path) as img:
                w, h = img.size
                if w * h > 1_048_576:
                    scale = math.sqrt(1_048_576 / (w * h))
                    resized = img.convert('RGB').resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.Resampling.LANCZOS)
                    buf = io.BytesIO()
                    resized.save(buf, format='PNG', optimize=True)
                    raw_bytes = buf.getvalue()
                else:
                    raw_bytes = file_path.read_bytes()
            row['images'] = [{'bytes': raw_bytes}]
    return rows


class BudgetTracking:
    def observe_generation(self, ids, budget, eos, stop_reason):
        endings = set(eos if isinstance(eos, (list, tuple)) else [eos])
        self.truncated |= stop_reason == 'aborted' or (len(ids) >= budget and ids[-1] not in endings)


class OfficeEnvironment(BudgetTracking):
    def __init__(self, messages, config):
        self.item = read(Path(config['catalog_path']))[config['task_id']]
        if messages != self.item['prompt']:
            raise ValueError('OfficeQA RL prompt mismatch')
        self.task_id = config['task_id']
        self.tools = offline._TOOL_SCHEMAS
        self.conversation = list(messages)
        self.docs = [config['docs_dir']]
        self.max_rounds = int(config.get('max_rounds', 24))
        self.rounds = 0; self.done = False; self.answer = ''; self.truncated = False

    def mark_truncated(self, reason):
        self.truncated = True

    def step(self, response):
        self.rounds += 1
        self.conversation.append({'role': 'assistant', 'content': response})
        matches = re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>', response, re.S)
        feedback = []
        if matches:
            for i, raw in enumerate(matches):
                try:
                    call = parse_call(raw, self.tools)
                    args = call['arguments']
                    if isinstance(args, str):
                        args = json.loads(args)
                    _, output = tool_runtime.run_tool(call['name'], args, allowed_roots=self.docs,
                                                      allowed_files=self.item['source_files'])
                except (ValueError, TypeError, KeyError, OSError) as error:
                    output = f'Tool error: {error}'
                feedback.append({'role': 'tool', 'tool_call_id': f'call_{self.rounds}_{i}', 'content': output})
        else:
            if '<answer>' in response.lower():
                self.answer = offline._extract_answer(response)
            self.done = True
        self.done |= self.rounds >= self.max_rounds
        self.conversation.extend(feedback)
        return {'done': self.done, 'observation': feedback}

    def score(self):
        verdict = evaluate(self.answer, self.item['answer']) if self.answer else {'em': 0.}
        passed = bool(verdict['em']) and not self.truncated
        return {'reward': float(passed), 'passed': passed, 'prediction': self.answer,
                'truncated': self.truncated, 'reason': 'SkillOpt normalized exact match'}

    def close(self):
        pass


class SheetEnvironment(BudgetTracking):
    def __init__(self, messages, config):
        from benchmarks.spreadsheetbench.grpo.environment import SpreadsheetEnvironment
        self.row = read(Path(config['catalog_path']))[config['task_id']]
        if messages != self.row['prompt'] or len(messages) != 1:
            raise ValueError('Spreadsheet RL prompt mismatch')
        self.inner = SpreadsheetEnvironment(messages[0]['content'], 5, 'hard',
                                            {config['task_id']: self.row['task']})
        self.inner.max_rounds = 30
        self.task_id = config['task_id']; self.truncated = False; self._score = None

    @property
    def conversation(self):
        return self.inner.conversation

    def mark_truncated(self, reason):
        self.truncated = True

    def step(self, response):
        return self.inner.step(response)

    def score(self):
        if self._score is not None:
            return self._score
        from benchmarks.spreadsheetbench.build_sft import BENCH
        from evaluation import compare_workbooks
        from open_spreadsheet import find_libreoffice
        output = self.inner.root / self.inner.output_rel
        passed = False
        if output.is_file() and not self.truncated:
            with tempfile.TemporaryDirectory(prefix='sb-rl-recalc-') as folder:
                temp = Path(folder); converted = temp/'out'; converted.mkdir()
                proc = subprocess.run([find_libreoffice(), f'-env:UserInstallation={(temp/"profile").as_uri()}',
                    '--headless', '--convert-to', 'xlsx:Calc MS Excel 2007 XML', '--outdir', str(converted), str(output)],
                    capture_output=True, text=True, timeout=120)
                recalculated = converted/output.name
                if proc.returncode or not recalculated.is_file():
                    raise RuntimeError('Formula recalculation failed; refuse false reward')
                folder = BENCH/'data/spreadsheetbench_verified_400_gt'/self.row['task']['spreadsheet_path']
                candidates = [folder/f'1_{self.task_id}_golden.xlsx', folder/'golden.xlsx']
                gold = next((p for p in candidates if p.is_file()), None)
                if gold is None:
                    raise RuntimeError('Missing Verified 400 ground truth')
                passed, _ = compare_workbooks(str(gold), str(recalculated),
                    self.row['task']['instruction_type'], self.row['task']['answer_position'])
        self._score = {'reward': float(passed), 'passed': bool(passed), 'truncated': self.truncated,
                       'reason': 'Verified 400 original case only; hard success'}
        return self._score

    def close(self):
        self.inner.close()


class LiveMathEnvironment(BudgetTracking):
    def __init__(self, messages, config):
        self.item = read(Path(config['catalog_path']))[config['task_id']]
        if messages != self.item['prompt']:
            raise ValueError('LiveMath RL prompt mismatch')
        self.task_id = config['task_id']
        self.conversation = list(messages)
        self.response = ''
        self.done = False
        self.truncated = False

    def mark_truncated(self, reason):
        self.truncated = True

    def step(self, response):
        self.response = response or ''
        self.conversation.append({'role': 'assistant', 'content': self.response})
        self.done = True
        return {'done': True, 'observation': []}

    def score(self):
        from recipe.livemathematicianbench.vendor.evaluator import evaluate as eval_math
        verdict = eval_math(self.response, self.item['correct_choice'], self.item['choices'])
        passed = bool(verdict['em']) and not self.truncated
        return {
            'reward': float(passed),
            'passed': passed,
            'prediction': verdict.get('predicted_label', ''),
            'truncated': self.truncated,
            'reason': 'SkillOpt shuffled-choice exact match',
        }

    def close(self):
        pass


class SearchQAEnvironment(BudgetTracking):
    def __init__(self, messages, config):
        self.item = read(Path(config['catalog_path']))[config['task_id']]
        if messages != self.item['prompt']:
            raise ValueError('SearchQA RL prompt mismatch')
        self.task_id = config['task_id']
        self.conversation = list(messages)
        self.response = ''
        self.done = False
        self.truncated = False

    def mark_truncated(self, reason):
        self.truncated = True

    def step(self, response):
        self.response = response or ''
        self.conversation.append({'role': 'assistant', 'content': self.response})
        self.done = True
        return {'done': True, 'observation': []}

    def score(self):
        from recipe.searchqa.evaluator import evaluate as eval_searchqa
        verdict = eval_searchqa(self.response, self.item.get('answers', []))
        passed = bool(float(verdict['em']) >= 1.0) and not self.truncated
        return {
            'reward': float(passed),
            'passed': passed,
            'em': float(verdict['em']),
            'f1': float(verdict['f1']),
            'prediction': verdict.get('predicted_answer', ''),
            'truncated': self.truncated,
            'reason': 'SQuAD normalized EM 0/1 reward',
        }

    def close(self):
        pass


class DocVQAEnvironment(BudgetTracking):
    def __init__(self, messages, config):
        self.item = read(Path(config['catalog_path']))[config['task_id']]
        self.task_id = config['task_id']
        self.conversation = list(messages)
        self.response = ''
        self.done = False
        self.truncated = False

    def mark_truncated(self, reason):
        self.truncated = True

    def step(self, response):
        self.response = response or ''
        self.conversation.append({'role': 'assistant', 'content': self.response})
        self.done = True
        return {'done': True, 'observation': []}

    def score(self):
        from recipe.docvqa.evaluator import evaluate as eval_docvqa
        verdict = eval_docvqa(self.response, self.item.get('answers', []))
        anls = 0.0 if self.truncated else float(verdict['anls'])
        passed = bool(anls >= 0.999)
        return {
            'reward': anls,
            'anls': anls,
            'passed': passed,
            'prediction': verdict.get('predicted_answer', ''),
            'truncated': self.truncated,
            'reason': 'DocVQA continuous ANLS reward',
        }

    def close(self):
        pass


def create_environment(messages, config):
    benchmark = config['benchmark']
    if benchmark == 'officeqa':
        return OfficeEnvironment(messages, config)
    if benchmark == 'livemathematicianbench':
        return LiveMathEnvironment(messages, config)
    if benchmark == 'searchqa':
        return SearchQAEnvironment(messages, config)
    if benchmark == 'docvqa':
        return DocVQAEnvironment(messages, config)
    return SheetEnvironment(messages, config)


def training_metadata(config):
    bmk = config['environment_config']['benchmark']
    reward_desc = (
        'continuous DocVQA ANLS in [0, 1]'
        if bmk == 'docvqa'
        else 'native terminal correctness: 1 or 0'
    )
    return {'heldout_used': False, 'reward': reward_desc,
            'fixed_skill': True, 'tool_observations_supervised': False,
            'sampling': 'fresh on-policy eight trajectories per optimizer update',
            'benchmark': bmk}
