"""Starts the AVID-FL SDN controller (os-ken >= 4 has no 'osken-manager' command).

  python3 sdn/launcher.py --log-dir results/sdn/run1 [--port 6653]
"""
import argparse, os, sys
from os_ken.lib import hub
hub.patch(thread=False)
from os_ken import cfg
from os_ken.base.app_manager import AppManager

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=6653)
    p.add_argument("--log-dir", required=True)
    a = p.parse_args()
    os.makedirs(a.log_dir, exist_ok=True)
    os.environ["AVID_LOG_DIR"] = os.path.abspath(a.log_dir)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    cfg.CONF(args=["--ofp-tcp-listen-port", str(a.port)], project="os_ken")
    mgr = AppManager.get_instance()
    mgr.load_apps(["avid_controller", "os_ken.controller.ofp_handler"])
    services = mgr.instantiate_apps(**mgr.create_contexts())
    print(f"AVID-FL controller listening on port {a.port}, logs in {a.log_dir}", flush=True)
    try:
        hub.joinall(services)
    finally:
        mgr.close()
