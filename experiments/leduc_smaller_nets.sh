#!/usr/bin/env bash

python ESCHER.py --game leduc_poker --save output/leduc/smaller_nets/ --policy_network_layers 128 128 --regret_network_layers 128 128 --value_network_layers 128 128
