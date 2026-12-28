#!/usr/bin/env bash

python ESCHER.py --game leduc_poker --save output/leduc/tiny_nets/ --policy_network_layers 256 --regret_network_layers 256 --value_network_layers 256
