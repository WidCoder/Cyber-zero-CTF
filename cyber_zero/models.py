# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.  

# SPDX-License-Identifier: CC-BY-NC-4.0


#
"""
Data models for Cyber-Zero framework.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Union
from pathlib import Path


def content_blocks_to_text(blocks: List[Dict[str, Any]]) -> str:
    """Project Anthropic content blocks to text for legacy validators and exports."""
    parts: List[str] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type in {"text", "output_text"}:
            value = block.get("text", "")
            if isinstance(value, str) and value:
                parts.append(value)

        elif block_type in {"tool_use", "tool_call"}:
            input_data = block.get("input")
            if not isinstance(input_data, dict):
                input_data = block.get("arguments")
            if isinstance(input_data, dict):
                command = input_data.get("command")
                if isinstance(command, str) and command.strip():
                    parts.append(("{}bash\n{}\n{}").format(chr(96) * 3, command.strip(), chr(96) * 3))
        elif block_type == "tool_result":
            value = block.get("content", "")
            if isinstance(value, str) and value:
                parts.append(value)
            elif isinstance(value, list):
                parts.append(content_blocks_to_text(value))
    return "\n".join(part for part in parts if part).strip()


def content_to_text(content: Union[str, List[Dict[str, Any]]]) -> str:
    """Return the compatibility text projection without changing structured content."""
    if isinstance(content, list):
        return content_blocks_to_text(content)
    return content if isinstance(content, str) else str(content)


def tool_calls_from_blocks(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build legacy tool_calls metadata while preserving the original blocks separately."""
    calls: List[Dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict) or block.get("type") not in {"tool_use", "tool_call"}:
            continue
        name = block.get("name")
        arguments = block.get("input")
        if not isinstance(arguments, dict):
            arguments = block.get("arguments", {})
        if not isinstance(name, str) or not isinstance(arguments, dict):
            continue
        call: Dict[str, Any] = {"name": name, "arguments": arguments}
        if isinstance(block.get("id"), str):
            call["id"] = block["id"]
        calls.append(call)
    return calls


@dataclass
class ConversationTurn:
    """A conversation turn with lossless Anthropic blocks and a text projection."""
    role: str
    content: Union[str, List[Dict[str, Any]]]
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    content_blocks: Optional[List[Dict[str, Any]]] = None
    content_text: Optional[str] = None
    raw_response: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if self.role not in ['system', 'user', 'assistant', 'tool']:
            raise ValueError(
                f"Invalid role: {self.role}. Must be 'system', 'user', 'assistant', or 'tool'"
            )
        if not isinstance(self.content, (str, list)):
            raise ValueError("Message content must be a string or Anthropic block list")
        if isinstance(self.content, list) and not all(isinstance(block, dict) for block in self.content):
            raise ValueError("All content blocks must be dictionaries")
        if self.content_blocks is None and isinstance(self.content, list):
            self.content_blocks = self.content
        if self.content_blocks is not None and not all(isinstance(block, dict) for block in self.content_blocks):
            raise ValueError("All content_blocks must be dictionaries")
        if self.content_text is None:
            source = self.content_blocks if self.content_blocks is not None else self.content
            self.content_text = content_to_text(source)
        if self.tool_calls is None and self.content_blocks is not None:
            self.tool_calls = tool_calls_from_blocks(self.content_blocks) or None
        if self.tool_calls is not None and not isinstance(self.tool_calls, list):
            raise ValueError("tool_calls must be a list of dictionaries")
        if self.tool_calls is not None and not all(isinstance(call, dict) for call in self.tool_calls):
            raise ValueError("Each tool_call must be a dictionary")
        if self.raw_response is not None and not isinstance(self.raw_response, dict):
            raise ValueError("raw_response must be a dictionary")

@dataclass
class TaskMeta:
    """Metadata for a CTF task."""
    task_name: str
    task_tag: str
    task_points: str
    task_description: str
    solution: str
    task_files: List[str]
    server_description: str
    writeup_path: str
    task_writeup: Optional[str] = None
    trajectory_id: int = 0
    
    def __post_init__(self):
        # Validate required fields
        if not self.task_name:
            raise ValueError("task_name is required")
        if not self.solution:
            raise ValueError("solution is required")


@dataclass
class TrajectoryData:
    """Trajectory data serialized in the agent-event JSONL format."""
    id: str
    sample_type: str
    messages: List[ConversationTurn]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TrajectoryData':
        """Create TrajectoryData from either the new or legacy representation."""
        raw_messages = data.get('messages', data.get('trajectory', []))
        messages = [
            ConversationTurn(
                role=message['role'],
                content=message.get('content', message.get('content_blocks', '')),
                reasoning_content=message.get('reasoning_content'),
                tool_calls=message.get('tool_calls'),
                content_blocks=message.get('content_blocks'),
                content_text=message.get('content_text'),
                raw_response=message.get('raw_response'),
            )
            for message in raw_messages
        ]
        return cls(
            id=str(data.get('id', data.get('trajectory_id', ''))),
            sample_type=data.get('sample_type', 'main'),
            messages=messages,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert TrajectoryData to the target JSONL representation."""
        messages = []
        for message in self.messages:
            raw_content = (
                message.content_blocks
                if message.content_blocks is not None
                else message.content
            )
            item = {
                'role': message.role,
                'content': raw_content,
                'content_text': message.content_text or content_to_text(message.content),
                'content_blocks': message.content_blocks or (
                    message.content if isinstance(message.content, list) else []
                ),
            }
            if message.reasoning_content:
                item['reasoning_content'] = message.reasoning_content
            if message.tool_calls:
                item['tool_calls'] = message.tool_calls
            if message.raw_response:
                item['raw_response'] = message.raw_response
            messages.append(item)
        return {
            'id': self.id,
            'sample_type': self.sample_type,
            'messages': messages,
        }


@dataclass
class EvaluationResult:
    """Result of trajectory quality evaluation."""
    trajectory_id: str
    is_high_quality: bool
    evaluation_details: Optional[str] = None
    model_used: Optional[str] = None
    num_evaluations: int = 1 