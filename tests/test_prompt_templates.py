"""Tests for prompt template selection and formatting."""

import pytest

from src.utils.prompt_templates import (
    get_prompter,
    get_stop_token_ids,
    BasePrompter,
    Llama2Prompter,
    Llama3Prompter,
    VicunaPrompter,
    QwenPrompter,
    FalconPrompter,
    MPTPrompter,
    MPTChatPrompter,
)


class TestGetPrompter:
    """Tests for the get_prompter factory function."""

    def test_llama2_default(self):
        prompter = get_prompter("llama", "meta-llama/Llama-2-7b-chat-hf")
        assert isinstance(prompter, Llama2Prompter)

    def test_llama3_variant(self):
        prompter = get_prompter("llama", "meta-llama/Llama-3-8b-chat")
        assert isinstance(prompter, Llama3Prompter)

    def test_vicuna_variant(self):
        prompter = get_prompter("llama", "lmsys/vicuna-7b-v1.5")
        assert isinstance(prompter, VicunaPrompter)

    def test_qwen(self):
        prompter = get_prompter("qwen", "Qwen/Qwen2-7B-Instruct")
        assert isinstance(prompter, QwenPrompter)

    def test_falcon(self):
        prompter = get_prompter("falcon", "tiiuae/falcon-7b")
        assert isinstance(prompter, FalconPrompter)

    def test_mpt_base(self):
        prompter = get_prompter("mpt", "mosaicml/mpt-7b")
        assert isinstance(prompter, MPTPrompter)

    def test_mpt_chat(self):
        prompter = get_prompter("mpt", "mosaicml/mpt-7b-chat")
        assert isinstance(prompter, MPTChatPrompter)

    def test_unsupported_type(self):
        with pytest.raises(ValueError, match="Unsupported model type"):
            get_prompter("gpt2", "openai/gpt2")


class TestPromptFormatting:
    """Tests for prompt template formatting."""

    def test_insert_prompt(self):
        prompter = FalconPrompter()
        prompter.insert_prompt("Hello!")
        assert "Hello!" in prompter.model_input
        assert "User" in prompter.model_input
        assert "Assistant" in prompter.model_input

    def test_qwen_formatting(self):
        prompter = QwenPrompter()
        prompter.insert_prompt("What is AI?")
        assert "<|im_start|>" in prompter.model_input
        assert "What is AI?" in prompter.model_input

    def test_update_template_preserves_history(self):
        prompter = FalconPrompter()
        prompter.insert_prompt("Hello")
        prompter.update_template("Hi there!")
        prompter.insert_prompt("How are you?")
        assert "Hello" in prompter.model_input
        assert "Hi there!" in prompter.model_input
        assert "How are you?" in prompter.model_input


class TestStopTokenIds:
    """Tests for stop token ID configuration."""

    def test_llama2_stop_tokens(self):
        tokens = get_stop_token_ids("llama", "meta-llama/Llama-2-7b-chat-hf")
        assert tokens == []

    def test_llama3_stop_tokens(self):
        tokens = get_stop_token_ids("llama", "meta-llama/Llama-3-8b-chat")
        assert 128001 in tokens
        assert 128009 in tokens

    def test_qwen_stop_tokens(self):
        tokens = get_stop_token_ids("qwen", "Qwen/Qwen2-7B")
        assert 151643 in tokens

    def test_unsupported_type(self):
        with pytest.raises(ValueError):
            get_stop_token_ids("gpt2", "")
