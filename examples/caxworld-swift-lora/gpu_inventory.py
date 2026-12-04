"""Read single-node training offers from the platform's SkyPilot runtime."""

import argparse
import json
import sys
from datetime import datetime, timezone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy', help='JSON from the active Train policy and procurement price book')
    parser.add_argument('--xuanji', action='store_true', help='Include the exact H100 NVL variant for Xuanji')
    args = parser.parse_args()
    policy = json.loads(args.policy)

    from envplatform_vast_search import offer_pages
    from sky.catalog import vast_live_market
    from sky.provision.vast import utils

    reliability, cuda = policy['min_reliability'], policy['min_cuda']
    provider = utils.vast.vast()
    observed = datetime.now(timezone.utc)
    shapes = []
    shapes_to_check = [('H200', 8, 130), ('H100', 8, 79), ('H200', 4, 130)]
    if args.xuanji:
        shapes_to_check = [('H100-NVL', 8, 92), ('H200', 4, 130), ('H200', 8, 130)]
    if not args.xuanji and 'H200:2' in policy['caps']:
        shapes_to_check.append(('H200', 2, 130))
    for gpu_type, count, vram_gib in shapes_to_check:
        gpu_family = 'H100' if gpu_type == 'H100-NVL' else gpu_type
        if gpu_type not in policy['gpu_types'] and gpu_family not in policy['gpu_types']:
            continue
        cap = policy['caps'].get(f'{gpu_type}:{count}', policy['caps'].get(f'{gpu_family}:{count}'))
        if cap is None:
            print(f'{gpu_type}:{count} has no procurement cap', file=sys.stderr)
            continue
        variants = vast_live_market.variants_for(gpu_type)
        if gpu_type == 'H100-NVL' and variants != ('H100 NVL',):
            print('H100-NVL requires a SkyPilot catalog with exact NVL support', file=sys.stderr)
            continue
        filters = {'cpu_ram_mib': 262144, 'cpus': 32, 'disk_space_gb': 300,
                   'gpu_ram_mib': vram_gib * 1024, 'min_direct_port_count': 1}
        query = (f'georegion=true verified=true disk_space>=300 num_gpus={count} '
                 f'cpu_ram>=262.144 cpu_cores_effective>=32 reliability>={reliability} '
                 f'cuda_max_good>={cuda} direct_port_count>=1 gpu_ram>={vram_gib} dph_total<={cap}')
        if policy.get('region'):
            query += f' geolocation={json.dumps(policy["region"][-2:])}'
        offers = {}
        for variant in variants:
            try:
                page = next(offer_pages(provider, f'{query} gpu_name="{variant}"', storage=300), ())
                for offer in page:
                    if utils._offer_rejection(offer, variants, count, filters, cuda, reliability, cap) is None:
                        offers[offer['id']] = offer
            except Exception as error:
                print(f'{gpu_type}:{count} {variant} inventory query failed ({type(error).__name__})',
                      file=sys.stderr)
        shapes.append({'gpu_type': gpu_type, 'gpus': count, 'offers': len(offers),
                       'min_vram_mib': min((offer['gpu_ram'] for offer in offers.values()), default=None),
                       'lowest_hourly_usd': min((offer['dph_total'] for offer in offers.values()), default=None)})
    print(json.dumps({'observed_at': observed.isoformat(), 'provider': 'vast', 'shapes': shapes}))


if __name__ == '__main__':
    main()
