from pathlib import Path
import json
import subprocess
import sys
import tempfile
import time

import httpx
root = Path(__file__).resolve().parent
from checkpoint import loaded_checkpoint, served_id
from engine import reserve_port

scope = sys.argv[1]
report_file = root / f'logs/context-{scope}-acceptance.json'
report = {'scope': scope, 'status': 'starting', 'results': {}}


def save():
    pending = report_file.with_suffix('.tmp')
    pending.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    pending.replace(report_file)


def wait_ready(call):
    began = time.monotonic()
    while time.monotonic() - began < 1050:
        state = call('GET', 'status')
        report['current'] = {key:state.get(key) for key in ('state','progress','error','warning','live','window','api')}
        save()
        if state['state'] == 'ready':
            report['boot_seconds'] = round(time.monotonic() - began, 2)
            return state
        if state['state'] == 'failed':
            raise RuntimeError(state['error'] or state['progress'])
        time.sleep(8)
    raise TimeoutError('engine startup')


def generate(client, base, path, payload, retain_response=False):
    first = usage = finish = None
    done = False
    answer = []
    started = time.monotonic()
    with client.stream('POST', base + '/v1/' + path, json=payload, timeout=httpx.Timeout(1800, connect=15)) as response:
        if not response.is_success:
            response.read()
            raise RuntimeError(f'{response.status_code} {response.text[:2000]}')
        for line in response.iter_lines():
            if not line.startswith('data: '):
                continue
            if line[6:] == '[DONE]':
                done = True
                break
            item = json.loads(line[6:])
            if item.get('error'):
                raise RuntimeError(item['error'])
            usage = item.get('usage') or usage
            for choice in item.get('choices', []):
                text = choice.get('text') or choice.get('delta', {}).get('content')
                if (text or choice.get('delta', {}).get('reasoning_content')) and first is None:
                    first = time.monotonic()
                if retain_response and text:
                    answer.append(text)
                finish = choice.get('finish_reason') or finish
    elapsed = time.monotonic() - started
    if not first or not usage or not done:
        raise RuntimeError(f'Incomplete result: first={first} usage={usage} finish={finish} done={done}')
    result = dict(usage=usage, finish_reason=finish, ttft_s=round(first-started,3),
                  elapsed_s=round(elapsed,3), decode_tok_s=round(usage['completion_tokens']/max(elapsed-(first-started),.001),2))
    if retain_response:
        result['answer'] = ''.join(answer)
    return result


save()
with tempfile.TemporaryDirectory(prefix='moet-context-') as folder, httpx.Client(trust_env=False, timeout=45) as client:
    stamp = Path(folder) / 'panel.json'
    with reserve_port() as sock:
        port = sock.getsockname()[1]
    report['api_port'] = port
    (stamp.parent / 'launcher-test-config.json').write_text(json.dumps({'load': {'port':port}}))
    panel = subprocess.Popen([sys.executable, '-B', str(root/'panel.py'), '--test-ready', str(stamp)],
                             cwd=root, creationflags=subprocess.CREATE_NO_WINDOW)
    call = None
    try:
        deadline = time.monotonic() + 30
        while not stamp.exists() and time.monotonic() < deadline:
            time.sleep(.1)
        session = json.loads(stamp.read_text())
        admin = f"http://127.0.0.1:{session['port']}/control/"
        headers = {'Authorization':'Bearer '+session['key']}
        base = f'http://127.0.0.1:{port}'
        def call(method, path, **kwargs):
            response = client.request(method, admin+path, headers=headers, **kwargs)
            if not response.is_success:
                raise RuntimeError(response.text)
            return response.json()
        stable = scope == 'stable'
        unlimited = scope == 'unlimited'
        requested = int(sys.argv[2]) if len(sys.argv)>2 else 1048576
        kv = int(sys.argv[3]) if len(sys.argv)>3 else 4608
        mtp = int(sys.argv[4]) if len(sys.argv)>4 else 2
        batch = int(sys.argv[5]) if len(sys.argv)>5 else 512
        config = dict(context=9216 if unlimited else 208192 if stable else requested, gpu_fraction=.905,
                      kv_mib=640 if unlimited else 1056 if stable else kv, kv_dtype='fp8', batch_tokens=batch,
                      mtp=mtp if loaded_checkpoint().mtp_shard else 0, expert_monitor=stable, auto_tune=False)
        report['config'] = config
        report['status'] = 'booting'
        save()
        call('PUT','load',json=call('GET','status')['load'] | config)
        state = wait_ready(call)
        info = client.get(base+'/v1/models').raise_for_status().json()['data'][0]
        report['window'] = info.get('max_model_len')
        report['status'] = 'testing'
        save()

        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(loaded_checkpoint().path/'tokenizer.json'))
        common = tokenizer.encode(' winter',add_special_tokens=False).ids[0]
        model = served_id()

        def sample():
            live = call('GET','status').get('live', {})
            return {key:live[key] for key in ('gpu','ram_available') if key in live}

        def needle_prompt(length):
            def encode(value):
                return tokenizer.encode(value, add_special_tokens=False).ids

            codes = ('CYAN-LYNX-3519', 'AMBER-OTTER-6247', 'VIOLET-CRANE-8931')
            records = [encode(f'\nThe archive record {name} contains the access code {code}.\n')
                       for name, code in zip(('ALPHA', 'BETA', 'GAMMA'), codes)]
            start = encode('<｜begin▁of▁sentence｜><｜User｜>Read this archive. Remember the access codes for ALPHA, BETA, and GAMMA.\n')
            finish = encode('\nReturn the three archive access codes ALPHA, BETA, and GAMMA in order. '
                            'Give only the three codes.<｜Assistant｜></think>')
            filler = encode('\nToday the history museum stayed open in winter. Its visitors saw landscapes. ')
            tokens = start.copy()
            for proportion, record in zip((.025,.50,.95), records):
                count = int(length * proportion) - len(tokens)
                tokens += (filler * ((count + len(filler) - 1) // len(filler)))[:count]
                tokens += record
            count = length - len(finish) - len(tokens)
            tokens += (filler * ((count + len(filler) - 1) // len(filler)))[:count]
            return tokens + finish, codes

        def long_check(length, needles=False):
            tag = f'{length}+256'
            report['active_test'] = tag
            save()
            tokens, codes = needle_prompt(length) if needles else ([common]*length, ())
            before = sample()
            result = generate(client, base,'completions',
                              dict(model=model,prompt=tokens,max_tokens=256,temperature=0,
                                   ignore_eos=True,stream=True), retain_response=needles)
            result.update(resources_before=before, resources_after=sample())
            if needles:
                answer = result.pop('answer')[:512]
                result['access_codes_found'] = {code:code in answer for code in codes}
                result['response_prefix'] = answer
            report['results'][tag] = result
            save()
            assert result['usage']['prompt_tokens'] == length and result['usage']['completion_tokens'] == 256, result

        long_check(4096)
        if stable or unlimited:
            request = dict(model=model+'-max',messages=[{'role':'user','content':
                '逐行输出中文的本机推理稳定性检查项。先输出检查项，再继续生成编号条目，不要总结。'}],
                temperature=0,ignore_eos=True,stream=True)
            for limit in (2048, None if unlimited else 8192):
                tag = f'chat-max-{limit or "default"}'
                report['active_test'] = tag
                save()
                result = generate(client,base,'chat/completions',request | ({'max_tokens':limit} if limit else {}))
                report['results'][tag] = result
                save()
                expected = limit or report['window'] - result['usage']['prompt_tokens']
                assert result['usage']['completion_tokens'] == expected, result
        if unlimited:
            report['active_test'] = 'raw-default'
            save()
            raw = generate(client, base, 'completions', dict(model=model, prompt=[common]*9000,
                           temperature=0, ignore_eos=True, stream=True))
            report['results']['raw-default'] = raw
            assert raw['usage']['total_tokens'] == 9216 and raw['usage']['completion_tokens'] == 216, raw
        windows = ([] if unlimited else [200256] if stable else [1048576] if '--final-only' in sys.argv
                   else [262144,524288,786432,1048576])
        for window in windows:
            if window <= (report['window'] or 0):
                long_check(window-256, needles=not stable)
        report['status'] = 'passed'
    except Exception as error:
        report.update(status='failed',error=repr(error))
        raise
    finally:
        save()
        if call:
            try:
                call('POST','quit')
            except (httpx.HTTPError, RuntimeError):
                pass
        panel.wait(timeout=90)
        report['panel_exit_code'] = panel.returncode
        save()
