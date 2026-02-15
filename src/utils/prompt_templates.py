"""
Prompt template management for supported model families.

Each model family (LLaMA, Falcon, MPT, Qwen) uses a different
conversation template for chat interactions. This module provides
a factory function to select the correct template based on model
type and path, plus stop-token configuration.

Supported model variants:
    - LLaMA 2 (with one-shot example)
    - LLaMA 3 (with header-based formatting)
    - Vicuna (LLaMA-based chat)
    - Falcon (simple and full variants)
    - MPT / MPT-Chat
    - Qwen / Qwen2

Usage:
    >>> prompter = get_prompter("llama", "meta-llama/Llama-2-7b-chat-hf")
    >>> prompter.insert_prompt("Hello!")
    >>> print(prompter.model_input)
"""

import logging
from typing import List, Optional

logger = logging.getLogger(__name__)


class BasePrompter:
    """Base conversation template with system instruction and role formatting.

    Args:
        system_inst: System instruction prepended to the conversation.
        role1: Label for the user role.
        role2: Label for the assistant role.
        sen_spliter: Separator between system/user/assistant messages.
        qa_spliter: Separator between Q&A rounds.
        decorator: Optional [start, stop] tags wrapping each message.
        colon: Separator between role name and message content.
    """

    def __init__(
        self,
        system_inst: Optional[str],
        role1: str,
        role2: str,
        sen_spliter: str = "\n",
        qa_spliter: str = "\n",
        decorator: Optional[List[str]] = None,
        colon: str = ":",
    ):
        self.system_inst = system_inst
        self.role1 = role1
        self.role2 = role2
        self.sen_spliter = sen_spliter
        self.qa_spliter = qa_spliter
        self.decorator = decorator
        self.colon = colon

        self.starter = decorator[0] if decorator else ""
        self.stopper = decorator[1] if decorator else ""

        if self.system_inst is None:
            self.template = (
                self.starter + self.role1 + self.colon + " {prompt}"
                + self.stopper + self.sen_spliter
                + self.starter + self.role2 + self.colon
            )
        else:
            self.template = (
                self.starter + self.system_inst + self.stopper
                + self.sen_spliter
                + self.starter + self.role1 + self.colon + " {prompt}"
                + self.stopper + self.sen_spliter
                + self.starter + self.role2 + self.colon
            )
        self.model_input: Optional[str] = None

    def insert_prompt(self, input_prompt: str) -> None:
        """Format a user prompt into the conversation template.

        Args:
            input_prompt: Raw user input text.
        """
        self.model_input = self.template.format(prompt=input_prompt)

    def update_template(self, outputs: str, chunk_prefilling: bool = False) -> None:
        """Update the template with assistant output for multi-turn dialogue.

        Args:
            outputs: The assistant's generated response text.
            chunk_prefilling: If True, use abbreviated template for KV cache reuse.
        """
        if chunk_prefilling:
            self.template = (
                self.role1 + self.colon + "{prompt}"
                + self.stopper + self.sen_spliter
                + self.starter + self.role2 + self.colon
            )
        else:
            self.template = (
                self.model_input + " " + outputs.strip()
                + self.stopper + self.qa_spliter
                + self.starter + self.role1 + self.colon + "{prompt}"
                + self.stopper + self.sen_spliter
                + self.starter + self.role2 + self.colon
            )
        self.model_input = None


class OneShotBasePrompter(BasePrompter):
    """Prompter initialized with a one-shot example conversation.

    Args:
        oneshot_example: List of [user_prompt, assistant_response].
        system_inst: System instruction text.
        role1: User role label.
        role2: Assistant role label.
        sen_spliter: Message separator.
        qa_spliter: Q&A round separator.
        decorator: Optional message wrapper tags.
    """

    def __init__(
        self,
        oneshot_example: List[str],
        system_inst: str,
        role1: str,
        role2: str,
        sen_spliter: str = "\n",
        qa_spliter: str = "\n",
        decorator: Optional[List[str]] = None,
    ):
        super().__init__(system_inst, role1, role2, sen_spliter, qa_spliter)
        assert len(oneshot_example) == 2, "One-shot example must be a list of 2 strings."
        self.insert_prompt(oneshot_example[0])
        self.update_template(oneshot_example[1])


class VicunaPrompter(BasePrompter):
    """Vicuna chat template."""

    def __init__(self):
        super().__init__(
            system_inst=(
                "A chat between a curious user and an artificial intelligence "
                "assistant. The assistant gives helpful, detailed, and polite "
                "answers to the user's questions."
            ),
            role1="USER",
            role2="ASSISTANT",
            sen_spliter=" ",
            qa_spliter="</s>",
        )


class Llama2Prompter(OneShotBasePrompter):
    """LLaMA 2 chat template with one-shot example."""

    def __init__(self, short_prompt: bool = False):
        system_inst = (
            "A chat between a curious human and an artificial intelligence "
            "assistant. The assistant gives helpful, detailed, and polite "
            "answers to the human's questions."
        )
        user_example = "Got any creative ideas for a 10 year old's birthday?"
        if short_prompt:
            assistant_example = (
                "Of course! Here are some creative ideas for a 10-year-old's birthday party:\n"
                "1. Treasure Hunt: Organize a treasure hunt in your backyard or nearby park.\n"
                "2. Science Party: Plan a science-themed party with fun experiments.\n"
                "Remember to tailor the activities to the birthday child's interests!"
            )
        else:
            assistant_example = (
                "Of course! Here are some creative ideas for a 10-year-old's birthday party:\n"
                "1. Treasure Hunt: Organize a treasure hunt in your backyard or nearby park.\n"
                "2. Science Party: Plan a science-themed party with fun experiments.\n"
                "3. Outdoor Movie Night: Set up a backyard movie night with a projector.\n"
                "4. DIY Crafts Party: Arrange a craft party with various supplies.\n"
                "5. Sports Olympics: Host a mini Olympics event with various games.\n"
                "Remember to tailor the activities to the birthday child's interests!"
            )
        super().__init__(
            oneshot_example=[user_example, assistant_example],
            system_inst=system_inst,
            role1="### Human",
            role2="### Assistant",
            sen_spliter="\n",
            qa_spliter="</s>",
        )


class Llama3Prompter(BasePrompter):
    """LLaMA 3 chat template with header-based formatting."""

    def __init__(self):
        super().__init__(
            system_inst="",
            role1="<|start_header_id|>user<|end_header_id|>\n\n",
            role2="<|start_header_id|>assistant<|end_header_id|>\n\n",
            sen_spliter="<|eot_id|>",
            qa_spliter="",
            colon="",
        )


class QwenPrompter(BasePrompter):
    """Qwen / Qwen2 chat template."""

    def __init__(self):
        super().__init__(
            system_inst=(
                "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. "
                "You are a helpful assistant.<|im_end|>\n"
            ),
            role1="<|im_start|>user\n",
            role2="<|im_start|>assistant\n",
            sen_spliter="<|im_end|>\n",
            qa_spliter="",
            colon="",
        )


class FalconPrompter(BasePrompter):
    """Falcon simple chat template."""

    def __init__(self):
        super().__init__(
            system_inst=None,
            role1="User",
            role2="Assistant",
            sen_spliter="\n\n",
            qa_spliter="\n\n",
        )


class MPTPrompter(BasePrompter):
    """MPT base chat template."""

    def __init__(self):
        super().__init__(
            system_inst=(
                "A chat between a curious human and an artificial intelligence "
                "assistant. The assistant gives helpful, detailed, and polite "
                "answers to the human's questions."
            ),
            role1="### Human",
            role2="### Assistant",
            sen_spliter="\n",
            qa_spliter="\n",
        )


class MPTChatPrompter(BasePrompter):
    """MPT-Chat template with im_start/im_end decorators."""

    def __init__(self):
        super().__init__(
            system_inst=(
                "system\n"
                "- You are a helpful assistant chatbot trained by MosaicML.\n"
                "- You answer questions.\n"
                "- You are excited to be able to help the user, but will refuse "
                "to do anything that could be considered harmful to the user.\n"
                "- You are more than just an information source, you are also able "
                "to write poetry, short stories, and make jokes."
            ),
            role1="user",
            role2="assistant",
            sen_spliter="\n",
            qa_spliter="\n",
            decorator=["<|im_start|>", "<|im_end|>"],
        )


def get_prompter(
    model_type: str,
    model_path: str = "",
    short_prompt: bool = False,
) -> BasePrompter:
    """Select the appropriate prompt template for a given model.

    Args:
        model_type: Model family name (llama, falcon, mpt, qwen).
        model_path: HuggingFace model path, used to detect sub-variants
            (e.g., vicuna, llama-3).
        short_prompt: Use shorter one-shot example for small context windows.

    Returns:
        A configured BasePrompter subclass instance.

    Raises:
        ValueError: If model_type is not supported.
    """
    model_type_lower = model_type.lower()
    model_path_lower = model_path.lower()

    if model_type_lower == "llama":
        if "vicuna" in model_path_lower:
            return VicunaPrompter()
        elif "llama-3" in model_path_lower or "llama3" in model_path_lower:
            return Llama3Prompter()
        else:
            return Llama2Prompter(short_prompt)
    elif model_type_lower == "falcon":
        return FalconPrompter()
    elif model_type_lower == "qwen" or "qwen" in model_path_lower:
        return QwenPrompter()
    elif model_type_lower == "mpt":
        if "chat" in model_path_lower:
            return MPTChatPrompter()
        return MPTPrompter()
    else:
        raise ValueError(
            f"Unsupported model type: {model_type}. "
            f"Supported types: llama, falcon, mpt, qwen"
        )


def get_stop_token_ids(model_type: str, model_path: str = "") -> List[int]:
    """Get model-specific stop token IDs for generation termination.

    Args:
        model_type: Model family name.
        model_path: HuggingFace model path for variant detection.

    Returns:
        List of token IDs that signal generation should stop.

    Raises:
        ValueError: If model_type is not supported.
    """
    model_type_lower = model_type.lower()
    model_path_lower = model_path.lower()

    if model_type_lower == "llama":
        if "llama-3" in model_path_lower or "llama3" in model_path_lower:
            return [128001, 128009]
        return []
    elif model_type_lower == "qwen":
        return [151643, 151645]
    elif model_type_lower == "falcon":
        return [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    elif model_type_lower == "mpt":
        if "chat" in model_path_lower:
            return [50278, 0]
        return []
    else:
        raise ValueError(
            f"Unsupported model type: {model_type}. "
            f"Supported types: llama, falcon, mpt, qwen"
        )
