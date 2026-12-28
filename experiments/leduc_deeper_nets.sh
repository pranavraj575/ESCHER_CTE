#!/usr/bin/env bash

python ESCHER.py --game leduc_poker --save output/leduc/deep_nets/ --policy_network_layers 256 256 128 --regret_network_layers 256 256 128 --value_network_layers 256 256 128
