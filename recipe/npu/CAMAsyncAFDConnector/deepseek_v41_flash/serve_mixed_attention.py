# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Bind one Attention service while preserving the visible HIXL peers."""

from vllm.entrypoints.cli.serve import ServeSubcommand
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.entrypoints.common.startup import cli_env_setup
from vllm.logger import configure_logging_from_args
from vllm.utils.argparse_utils import FlexibleArgumentParser


def main() -> None:
    cli_env_setup()
    parser = make_arg_parser(FlexibleArgumentParser(description=__doc__))
    parser.add_argument(
        "--attention-device-ids",
        type=int,
        nargs="+",
        required=True,
        help="Worker indices in the PA and DA services' common visible NPU list",
    )
    args = parser.parse_args()
    if args.device_ids is not None:
        parser.error("Use only --attention-device-ids for this deployment")
    # Ascend 7dcdb690 narrows ASCEND_RT_VISIBLE_DEVICES while parsing
    # --device-ids. HIXL needs the other service's EIDs on Layer 0. Pass the
    # worker assignment to vLLM after parsing and leave visibility untouched.
    args.device_ids = vars(args).pop("attention_device_ids")
    configure_logging_from_args(args)
    command = ServeSubcommand()
    command.validate(args)
    command.cmd(args)


if __name__ == "__main__":
    main()
