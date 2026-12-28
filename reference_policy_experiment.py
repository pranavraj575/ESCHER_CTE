if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    all_trials = [
        "default",  # default ESCHER
        "ESCHER_CTE",  # ESCHER CTE
        "true_NE",  # ESCHER given a mixed version of the true NE to start with
        "true_NE_warm",  # true NE + warm starting
    ]
    # TODO: implement warm starts
    parser.add_argument("--game", required=True, help="name of pyspiel game", action="store")
    parser.add_argument(
        "--trial",
        required=False,
        default="default",
        help="trial to use",
        choices=all_trials,
    )

    parser.add_argument("--plot", required=False, action="store", help="only plot past results")
    parser.add_argument("--recollect", required=False, action="store_true", help="collect results again")
    parser.add_argument(
        "--p",
        required=False,
        default=0.5,
        help="if mixing reference policy, how much should the mixed (i.e. uniform) policy be included",
        type=float,
    )
    parser.add_argument(
        "--iters",
        required=False,
        default=100,
        help="iterations",
        type=int,
    )
    args = parser.parse_args()
    from ESCHER_old_edit import ESCHERSolver, PolicyMixer
    import pyspiel
    import numpy as np
    import matplotlib.pyplot as plt, os
    import tensorflow as tf

    train_device = "cpu"

    tf.config.set_visible_devices([], "GPU")
    game_name = args.game

    TRIAL = args.trial
    recollect = args.recollect
    DIR = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(DIR, "tmp", "results", game_name, TRIAL)
    os.makedirs(save_path, exist_ok=True)

    game = pyspiel.load_game(game_name)

    convs_path = save_path + "_convs.npy"
    if not args.plot:
        print("saving convs to", convs_path)

    ref_policy = None
    solver = None
    if not args.plot and (TRIAL == "true_NE" or TRIAL == "true_NE_warm"):
        solver = pyspiel.CFRPlusSolver(game)
        print("solving game directly using pyspiel's CFR")
        for i in range(1420):
            if not i % 100:
                average_policy = solver.average_policy()
                exploit = pyspiel.exploitability(game, average_policy)
                print(f"iteration {i}; Exploitability: {exploit}")
            solver.evaluate_and_update_policy()
        average_policy = solver.average_policy()
        ref_policy = PolicyMixer(average_policy, game=game, uniform_p=args.p)

    iters = args.iters
    num_traversals = 500
    num_val_fn_traversals = 500
    regret_train_steps = 200
    val_train_steps = 200
    policy_net_train_steps = 1000
    batch_size_regret = 256
    batch_size_val = 256

    policy_network_layers = (128, 128)
    regret_network_layers = (128, 128)
    value_network_layers = (128, 128)

    check_exploitability_every = 10

    if not args.plot:
        if recollect or not os.path.exists(convs_path):
            deep_cfr_solver = ESCHERSolver(
                game,
                policy_network_layers=policy_network_layers,
                regret_network_layers=regret_network_layers,
                value_network_layers=value_network_layers,
                num_traversals=int(num_traversals),
                num_iterations=iters,
                check_exploitability_every=check_exploitability_every,
                compute_exploitability=True,
                regret_network_train_steps=regret_train_steps,
                policy_network_train_steps=policy_net_train_steps,
                batch_size_regret=batch_size_regret,
                value_network_train_steps=val_train_steps,
                save_regret_networks=os.path.join(save_path, "regrets"),
                batch_size_value=batch_size_val,
                train_device=train_device,
                reference_policy=ref_policy,
                all_actions=True,
            )

            sample_state = game.new_initial_state()
            if game_name == "kuhn_poker":
                sample_state.apply_action(1)
                sample_state.apply_action(0)
            else:
                while sample_state.is_chance_node():
                    sample_state.apply_action(np.random.choice(sample_state.legal_actions()))
            sample_player = sample_state.current_player()

            info_state, legal_actions_mask = deep_cfr_solver._get_info_state_legal_actions(
                state=sample_state, player=sample_player
            )

            regrets = deep_cfr_solver._regret_networks[sample_player](
                (tf.expand_dims(info_state, axis=0), legal_actions_mask), training=False
            )[0]
            all_regs = [regrets]
            all_convs = []
            for _ in range(10):
                regret, pol_loss, convs, nodes = deep_cfr_solver.solve(save_path_convs=save_path)
                regrets2 = deep_cfr_solver._regret_networks[sample_player](
                    (tf.expand_dims(info_state, axis=0), legal_actions_mask),
                    training=False,
                )[0]
                all_regs.append(regrets2)
                all_convs.append(convs)
                print("p1 card:", sample_state.information_state_string())
                print("regrets:")
                for reg in all_regs:
                    print("\t", reg)
                if solver is not None:
                    print(
                        "solved policy:",
                        solver.average_policy().action_probabilities(sample_state),
                    )
                print("convs", all_convs)
            quit()
    if args.plot:
        for trial in all_trials:
            convs_path = os.path.join(DIR, "tmp", "results", game_name, trial) + "_convs.npy"
            if os.path.exists(convs_path):
                print("loading convs from", convs_path)
                convs = np.load(convs_path)
                print(convs)
                plt.plot(
                    np.arange(len(convs)) * check_exploitability_every,
                    convs,
                    label=trial,
                )
            plt.xlabel("Epochs")
            plt.ylabel("exploitability (nash conv)")
            plt.ylim((0, plt.ylim()[1]))
        plt.legend()
        plt.savefig(args.plot)
        # plt.show()
        plt.close()
