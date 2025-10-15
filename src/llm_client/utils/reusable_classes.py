import enum
from typing import Any, Optional
from dataclasses import dataclass, field
from .general_utilities import ColorType, print_c


class RoleType(enum.Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    FUNCTION = "function"


class ContentType(enum.Enum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


@dataclass
class Message:
    content: Any
    content_type: ContentType = ContentType.TEXT
    agent_id: Optional[str] = None
    role: RoleType = field(init=False)
    model_name: Optional[str] = None
    model_provider: Optional[str] = None


@dataclass
class AssistantMessage(Message):
    role: RoleType = field(default=RoleType.ASSISTANT, init=False)


@dataclass
class UserMessage(Message):
    role: RoleType = field(default=RoleType.USER, init=False)


@dataclass
class SystemMessage(Message):
    role: RoleType = field(default=RoleType.SYSTEM, init=False)


@dataclass
class Conversation:
    messages: list[Message]
    metadata: Optional[dict[str, Any]] = None
    identifier: Optional[str | int] = None

    def display(self) -> None:
        """
        Display the conversation in a readable format.
        """
        if self.metadata:
            print_c(f"Metadata: {self.metadata}", ColorType.BLUE)
        print_c(f"Conversation ID: {self.identifier}", ColorType.BLUE)
        for message in self.messages:
            if message.role == RoleType.USER:
                print_c(f"User: {message.content}", ColorType.RED)
            elif message.role == RoleType.ASSISTANT:
                print_c(f"Assistant: {message.content}", ColorType.BLUE)
            elif message.role == RoleType.SYSTEM:
                print_c(f"System: {message.content}", ColorType.GREEN)
            else:
                print_c(
                    f"Unknown Role ({message.role}): {message.content}", ColorType.CYAN)

    def as_transcript(
            self,
            agent_display: Optional[str] = "agent",
            user_display: Optional[str] = "user",
            system_display: Optional[str] = "system",
            show_system_message: bool = False) -> str:
        """
        Convert the conversation to a transcript format.

        Args:
            show_system_message (bool): Whether to include system messages in the transcript.

        Returns:
            str: The formatted transcript.
        """
        transcript_lines = []
        for message in self.messages:
            if message.role == RoleType.USER:
                role_display = user_display or "User"
            elif message.role == RoleType.ASSISTANT:
                role_display = agent_display or "Assistant"
            elif message.role == RoleType.SYSTEM and show_system_message:
                role_display = system_display or "System"
            else:
                continue
            content = message.content if isinstance(
                message.content, str) else str(message.content)
            transcript_lines.append(f"[{role_display}]: {content}\n")
        return "\n".join(transcript_lines)
