"""
Main entry point for JEDI training, evaluation, and smoke testing.

Usage:
  # Run full Atari100k training on Boxing (CUDA):
  python -m jedi.main --game Boxing --device cuda --epochs 1000

  # Run quick pipeline smoke test (synthetic env):
  python -m jedi.main --smoke-test

  # Evaluate a trained model checkpoint:
  python -m jedi.main --game Boxing --checkpoint checkpoints/Boxing_checkpoint.pt --eval-only
"""
import argparse
import os
import sys

import torch

from .config import JediConfig
from .env_wrappers import DummyAtariEnv, make_env, ATARI100K_GAMES
from .train import JEDITrainer
from .metrics import compute_game_hns


def main():
    parser = argparse.ArgumentParser(description="JEDI: Joint Embedding Diffusion World Model")
    parser.add_argument("--game", type=str, default="Boxing", help="Atari100k game name, ManiSkill task name (e.g. PushCube-v1), or 'Dummy'")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast pipeline smoke test")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--env-steps-per-epoch", type=int, default=None, help="Environment collection steps per epoch (e.g. 500 or 2000)")
    parser.add_argument("--batch-size", type=int, choices=[32, 64, 128], default=32, help="Denoiser batch size")
    parser.add_argument("--stochastic-frameskip", action="store_true", help="Use random frameskip range [2, 6]")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-freq", type=int, default=10, help="Evaluate policy every N epochs")
    parser.add_argument("--eval-episodes", type=int, default=5, help="Number of evaluation episodes")
    parser.add_argument("--save-dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--record-video", action="store_true", default=True, help="Record evaluation MP4 video")
    parser.add_argument("--no-video", action="store_false", dest="record_video", help="Disable recording video")
    parser.add_argument("--video-dir", type=str, default="videos", help="Directory to save evaluation videos")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint file")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate checkpoint and exit")
    parser.add_argument("--list-games", action="store_true", help="List all 26 Atari100k benchmark games")

    args = parser.parse_args()

    if args.list_games:
        print("Atari100k Benchmark Games (26 total):")
        for g in ATARI100K_GAMES:
            print(f" - {g}")
        sys.exit(0)

    cfg = JediConfig()

    if args.smoke_test or args.game.lower() == "dummy":
        print("[JEDI] Running in SMOKE TEST mode with synthetic environment...")
        cfg.training_loop.training_steps_per_epoch = 3
        cfg.training_loop.env_steps_per_epoch = 60
        cfg.training_loop.denoiser_batch_size = 4
        cfg.training_loop.other_batch_size = 4
        cfg.sequence.train_len_R = 8
        cfg.rl.imagination_horizon = 4
        num_epochs = args.epochs if args.epochs is not None else 2
        env = DummyAtariEnv(num_actions=cfg.actor_critic.num_actions, image_hw=cfg.env.image_hw)
        game_name = "Dummy"
    else:
        cfg.training_loop.denoiser_batch_size = args.batch_size
        cfg.training_loop.other_batch_size = args.batch_size
        num_epochs = args.epochs if args.epochs is not None else 50
        cfg.adjust_for_epochs(num_epochs)
        if args.env_steps_per_epoch is not None:
            cfg.training_loop.env_steps_per_epoch = args.env_steps_per_epoch
        game_name = args.game
        print(f"[JEDI] Initializing environment for '{game_name}'...")
        env = make_env(
            task_name=game_name,
            image_hw=cfg.env.image_hw,
            frameskip=cfg.env.frameskip,
            stochastic_frameskip=args.stochastic_frameskip,
        )

    trainer = JEDITrainer(cfg, env, device=args.device)
    print(f"[JEDI] Trainer initialized on device={args.device}, num_actions={cfg.actor_critic.num_actions}")

    if args.checkpoint:
        print(f"[JEDI] Loading checkpoint from '{args.checkpoint}'...")
        trainer.load_checkpoint(args.checkpoint)

    def _format_eval(res):
        v_path = None
        if isinstance(res, tuple):
            res, v_path = res[0], res[1]

        v_info = f" | Video: {res['video_path']}" if isinstance(res, dict) and "video_path" in res else (f" | Video: {v_path}" if v_path else "")
        if isinstance(res, dict):
            return f"Task: {game_name} | Dense Return: {res['reward']:.2f} | Success Rate: {res['success_rate']*100:.1f}%{v_info}"
        else:
            hns = compute_game_hns(game_name, res)
            return f"Game: {game_name} | Mean Score: {res:.2f} | HNS: {hns:.4f}{v_info}"

    if args.eval_only:
        print(f"[JEDI] Evaluating policy over {args.eval_episodes} episodes...")
        score = trainer.evaluate_policy(
            n_episodes=args.eval_episodes,
            save_video=args.record_video,
            video_dir=args.video_dir,
            video_prefix=game_name,
            epoch=0,
        )
        print(f"[JEDI Result] {_format_eval(score)}")
        sys.exit(0)

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, f"{game_name}_checkpoint.pt")

    print(f"[JEDI] Starting training loop for {num_epochs} epochs...")
    try:
        from tqdm import tqdm
        pbar = tqdm(trainer.training_loop(num_epochs=num_epochs), total=num_epochs, desc=f"Training [{game_name}]")
    except ImportError:
        pbar = trainer.training_loop(num_epochs=num_epochs)

    for stats in pbar:
        epoch = stats["epoch"]
        act_loss_str = f"{stats['actor_loss']:.6f}" if abs(stats['actor_loss']) >= 1e-6 else f"{stats['actor_loss']:.2e}"
        loss_info = (
            f"Epoch {epoch:03d}/{num_epochs:03d} | "
            f"Diff Loss: {stats['diffusion_loss']:.4f} | "
            f"Reward/End Loss: {stats['reward_end_loss']:.4f} | "
            f"Actor Loss: {act_loss_str} | "
            f"Critic Loss: {stats['critic_loss']:.4f}"
        )
        if hasattr(pbar, "set_postfix"):
            pbar.set_postfix({
                "diff": f"{stats['diffusion_loss']:.3f}",
                "re": f"{stats['reward_end_loss']:.3f}",
                "act": act_loss_str,
                "crit": f"{stats['critic_loss']:.3f}"
            })
            pbar.write(loss_info)
        else:
            print(loss_info)

        if not args.smoke_test and (epoch + 1) % args.eval_freq == 0:
            eval_score = trainer.evaluate_policy(
                n_episodes=args.eval_episodes,
                save_video=args.record_video,
                video_dir=args.video_dir,
                video_prefix=game_name,
                epoch=epoch,
            )
            msg = f"   >>> Eval Epoch {epoch:03d} | {_format_eval(eval_score)}"
            if hasattr(pbar, "write"):
                pbar.write(msg)
            else:
                print(msg)
            trainer.save_checkpoint(ckpt_path)

    if not args.smoke_test:
        trainer.save_checkpoint(ckpt_path)
        final_score = trainer.evaluate_policy(
            n_episodes=args.eval_episodes,
            save_video=args.record_video,
            video_dir=args.video_dir,
            video_prefix=game_name,
            epoch=num_epochs,
        )
        print(f"[JEDI Training Finished] {_format_eval(final_score)}")



if __name__ == "__main__":
    main()

