# SD-IoT experiment on a Raspberry Pi

The paper's SDN results were produced on a Raspberry Pi 5 (8 GB, Raspberry Pi OS based
on Debian 13, Linux 6.18, Open vSwitch kernel datapath, Python 3.13). The 18 runs are
summarised in `../results/sdn/`.

An emulated software-defined IoT network (Mininet + Open vSwitch, OpenFlow 1.3) with
30 IoT devices, 3 edge switches, a core switch and the FL server. The AVID-FL server
asks the SDN controller (os-ken) for a **graduated response**:

| Evidence of a device | Network action | Reversible |
|---|---|---|
| >= 1/alpha (20) | **rate-limit** all its traffic (OpenFlow meter, 1 Mbit/s, burst 100 kbit) | yes: restored when evidence drops below 20 |
| >= N/alpha (600) | **isolate**: drop all its traffic | no |

Every model download/upload of every round travels through the emulated network.
Local training is simulated by the server (same code as the main experiments), so all
30 devices fit on one Pi and colluding attacks (ALIE) are reproducible.

## 1. One-time setup on the Pi (64-bit Raspberry Pi OS)

```
uname -m                      # must print aarch64
sudo apt update
sudo apt install -y mininet openvswitch-switch python3-numpy python3-matplotlib \
                    python3-venv ethtool iproute2 iputils-ping tmux
sudo systemctl enable --now openvswitch-switch
python3 -m venv ~/sdnenv
~/sdnenv/bin/pip install os-ken
```

## 2. Copy the project from the Mac to the Pi

On the **Mac** (replace `pi@192.168.1.50` with your Pi's user and IP address):
```
cd ~/Library/CloudStorage/OneDrive-Al-BahaUniversity/Reserach_Activity/MySinglePaper10_26/evfl
rsync -av --exclude results --exclude cache --exclude __pycache__ ./ pi@192.168.1.50:~/AVID-FL/
```

## 3. Quick test on the Pi (about 1 minute)

```
cd ~/AVID-FL
sudo python3 sdn/topo.py --osken-python ~/sdnenv/bin/python3 --scenario alie_onoff --rounds 15 --out results/sdn_test
```
It should print `30/30 devices connected`-style progress and end with a line like
`done ...: TPR ..., false accusations 0, ..., actions {...}`.

## 4. The experiments for the paper (about 1-2 hours)

Run inside `tmux` so it keeps going if the SSH connection drops
(`tmux new -s sdn`; detach with Ctrl+B then D; come back with `tmux attach -t sdn`):
```
cd ~/AVID-FL
sudo python3 sdn/topo.py --osken-python ~/sdnenv/bin/python3 --scenario paper --seeds 3
```
Scenarios: no attack, ALIE on/off, scaling on/off, label flip on/off, noise, sign flip
(30% attackers), seeds 0-2. Finished runs are skipped if you start it again.

## 5. Tables and figures

```
python3 sdn/analyze_sdn.py
```
Writes `figures/tab_sdn.tex`, `fig_sdn_timeline.pdf`, `fig_sdn_latency.pdf`,
`fig_sdn_upload.pdf`. Copy them to the Mac, e.g. on the **Mac**:
```
scp -r pi@192.168.1.50:~/AVID-FL/figures/tab_sdn.tex pi@192.168.1.50:~/AVID-FL/figures/fig_sdn_* ./figures/
scp -r pi@192.168.1.50:~/AVID-FL/results/sdn ./results/
```
and upload the `figures/` files to Overleaf as before.

## Options (`sdn/topo.py --help`)
`--bw` device link Mbit/s (20), `--delay` (2ms), `--rate-kbps` rate limit (1000),
`--deadline` seconds per round (20), `--datapath auto|kernel|user` (auto uses the kernel
datapath if the openvswitch module is available, otherwise the userspace one).

## If something goes wrong
- `No module named mininet`: `sudo apt install -y python3-mininet`.
- `controller did not start`: look at `results/sdn/<run>/controller.out`.
- Leftover state after a crash: `sudo mn -c`.
