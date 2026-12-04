"""Physical self-test telemetry; a generic serial port is not board detection."""
import argparse
import json
from types import SimpleNamespace
from verification.track2.qualification import board


def run_hardware_bringup(require_hardware=False,port=None):
    result=board(SimpleNamespace(port=port),{})[0]
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',help='Explicit port for the programmed Arty A7-100T')
    parser.add_argument('--require-hardware',action='store_true')
    args=parser.parse_args()
    result=run_hardware_bringup(args.require_hardware,args.port)
    raise SystemExit(1 if result['status']=='fail' or (args.require_hardware and result['status']!='pass') else
                     77 if result['status']=='skipped' else 0)
