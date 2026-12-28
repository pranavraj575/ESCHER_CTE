#!/usr/bin/env bash

python ESCHER.py --save output/kuhn/deep_nets/ --policy_network_layers 256 256 128 --regret_network_layers 256 256 128 --value_network_layers 256 256 128
