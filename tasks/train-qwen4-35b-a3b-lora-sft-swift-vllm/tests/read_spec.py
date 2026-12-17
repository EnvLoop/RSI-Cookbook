"""Read the public frozen Job specification through the installed SDK transport."""
import json
import os
import re
import sys
from typing import Any


def read(client: Any, job_id: str) -> dict[str, Any]:
    if not re.fullmatch(r'job_[A-Za-z0-9_]+', job_id):
        raise ValueError('Invalid Job ID')
    page = client.training_jobs.transport.request('GET', f'/v1/jobs/{job_id}/spec')
    if page.get('job_id') != job_id or page.get('next_cursor'):
        raise ValueError('Expected one complete frozen Job specification')
    members = page['members']
    if len(members) != 1 or len(members[0]['specifications']) != 1:
        raise ValueError('Expected one frozen Job execution')
    spec = members[0]['specifications'][0]
    if spec.get('status') != 'complete':
        raise ValueError('Frozen Job specification unavailable')
    return {'job_id': job_id, 'request_id': page['request_id'], 'spec': spec['configuration']}


def main() -> None:
    from envloop import Client

    with Client.remote(api_url=os.environ['ENVLOOP_BASE_URL'], api_key=os.environ['ENVLOOP_API_KEY'],
                       workspace_id=os.environ['ENVLOOP_WORKSPACE_ID'], project_id=os.environ['ENVLOOP_PROJECT_ID'],
                       config=False, timeout=20) as client:
        print(json.dumps(read(client, sys.argv[1]), allow_nan=False))


if __name__ == '__main__':
    main()
