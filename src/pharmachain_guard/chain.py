import hashlib
import json


sha = lambda b: hashlib.sha256(b).hexdigest()
kd = lambda k: sha(json.dumps(k, sort_keys=True).encode())


def chain_ok(recs, anchor0='0' * 64):
    prev = anchor0
    for r in recs:
        if sha((prev + json.dumps(r['body'], sort_keys=True)).encode()) != r['hash']:
            return False
        prev = r['hash']
    return True


def chain_head(recs, anchor0='0' * 64):
    prev = anchor0
    for r in recs:
        prev = sha((prev + json.dumps(r['body'], sort_keys=True)).encode())
    return prev


def rechain(recs, anchor0='0' * 64):
    prev = anchor0
    for r in recs:
        r['hash'] = sha((prev + json.dumps(r['body'], sort_keys=True)).encode())
        prev = r['hash']
    return prev
