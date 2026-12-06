"""Chat Service Models - Full old backend compatibility.

Includes:
- ResonantChat: Chat conversation container with Hash Sphere support
- ResonantChatMessage: Individual message with resonance hashing and 3D coordinates
- Conversation/Message: Legacy models for backwards compatibility
"""
from datetime import datetime
import uuid

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, LargeBinary, String, Text, JSON
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.sql import func

from .db import Base


class ResonantChat(Base):
    """Chat conversation container with Hash Sphere support.
    
    Ported from old backend: ResonantGraphAIV0.1/backend/fastapi_app/models/governance/resonant_chat.py
    """
    __tablename__ = "resonant_chats"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    org_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    # Hash Sphere universe isolation
    universe_id = Column(String(32), index=True, nullable=True)
    title = Column(String(255), default="New Chat")
    status = Column(String(50), default="active")  # active, archived, deleted
    
    # Shared Agent Support: agent_hash for shared memory
    agent_hash = Column(String(64), index=True, nullable=True)
    
    meta_data = Column(JSON, default=dict)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class ResonantChatMessage(Base):
    """Individual message in a chat with resonance hashing and 3D coordinates.
    
    Ported from old backend: ResonantGraphAIV0.1/backend/fastapi_app/models/governance/resonant_chat.py
    """
    __tablename__ = "resonant_chat_messages"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chat_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    role = Column(String(20), nullable=False)  # user, assistant, system
    content = Column(Text, nullable=False)
    
    # AI Provider tracking
    ai_provider = Column(String(50), nullable=True)  # chatgpt, claude, gemini, resonant-brain
    
    # Hash Sphere fields
    hash = Column(String(255), index=True, nullable=True)  # Resonance hash
    resonance_score = Column(Float, nullable=True)  # 0-1
    
    # 3D semantic space coordinates
    xyz_x = Column(Float, nullable=True)
    xyz_y = Column(Float, nullable=True)
    xyz_z = Column(Float, nullable=True)
    
    # Shared Agent Support
    agent_hash = Column(String(64), index=True, nullable=True)
    
    meta_data = Column(JSON, default=dict)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


# Legacy models for backwards compatibility
class Conversation(Base):
    """Legacy conversation model - use ResonantChat for new code."""
    __tablename__ = "conversations"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), index=True, nullable=True)
    org_id = Column(UUID(as_uuid=True), index=True, nullable=True)
    title = Column(String(255), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class Message(Base):
    """Legacy message model - use ResonantChatMessage for new code."""
    __tablename__ = "messages"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    role = Column(String(32), nullable=False)  # user / assistant / system
    content = Column(Text, nullable=False)
    
    # Hash Sphere fields (added for compatibility)
    hash = Column(String(255), index=True, nullable=True)
    resonance_score = Column(Float, nullable=True)
    xyz_x = Column(Float, nullable=True)
    xyz_y = Column(Float, nullable=True)
    xyz_z = Column(Float, nullable=True)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class AgentFeedback(Base):
    """User feedback for agent responses - persisted for learning.
    
    This table stores thumbs up/down feedback to:
    1. Track agent performance over time
    2. Influence agent selection for future responses
    3. Enable continuous improvement of agent quality
    """
    __tablename__ = "agent_feedback"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    message_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    user_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    agent_type = Column(String(100), index=True, nullable=False)  # reasoning, code, review, etc.
    feedback_type = Column(String(20), nullable=False)  # positive, negative
    
    # Context for learning
    task_preview = Column(String(500), nullable=True)  # First 500 chars of user message
    response_preview = Column(String(1000), nullable=True)  # First 1000 chars of response
    comment = Column(String(500), nullable=True)  # Optional user comment
    
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class AgentPerformanceScore(Base):
    """Aggregated agent performance scores - updated on each feedback.
    
    Stores computed scores for quick lookup during agent routing.
    """
    __tablename__ = "agent_performance_scores"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    agent_type = Column(String(100), unique=True, index=True, nullable=False)
    
    # Aggregated stats
    positive_count = Column(Float, default=0)
    negative_count = Column(Float, default=0)
    total_count = Column(Float, default=0)
    satisfaction_rate = Column(Float, default=0.5)  # 0-1
    quality_score = Column(Float, default=0.5)  # Bayesian smoothed score
    
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class HallucinationSettings(Base):
    """Per-user hallucination detection settings - persisted across restarts."""
    __tablename__ = "hallucination_settings"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(String(255), unique=True, index=True, nullable=False)
    system_prompt_grounding = Column(Float, default=1)  # 1=on, 0=off
    llm_as_judge = Column(Float, default=0)
    knowledge_base_check = Column(Float, default=0)
    settings_updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class KnowledgeBaseEntryDB(Base):
    """User-uploaded knowledge base entries for hallucination cross-referencing."""
    __tablename__ = "knowledge_base_entries"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(String(255), index=True, nullable=False)
    title = Column(String(500), nullable=False)
    content = Column(Text, nullable=False)
    entry_type = Column(String(50), default="fact")  # fact, document, data, book_excerpt
    file_name = Column(String(500), nullable=True)  # original filename if uploaded
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class ToolClassifierModel(Base):
    """Persisted trained ML classifier for tool routing.
    Stored in DB so it survives container restarts and gets smarter over time.
    NOTE: table name kept as skill_classifier_models for backward compat (no migration needed)."""
    __tablename__ = "skill_classifier_models"

    id = Column(Integer, primary_key=True, autoincrement=True)
    version = Column(Integer, nullable=False, default=1)
    model_blob = Column(LargeBinary, nullable=False)  # pickled classifier
    n_samples = Column(Integer, default=0)
    train_accuracy = Column(Float, default=0.0)
    cv_accuracy = Column(Float, default=0.0)
    stats_json = Column(JSON, default={})
    is_active = Column(Boolean, default=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class ToolActiveSample(Base):
    """Active learning sample collected from production usage.
    Accumulates over time for periodic retraining.
    NOTE: table name kept as skill_active_samples for backward compat (no migration needed)."""
    __tablename__ = "skill_active_samples"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_message = Column(Text, nullable=False)
    predicted_tool = Column("predicted_skill", String(100), nullable=True)  # None = general chat
    confidence = Column(Float, nullable=False)
    method = Column(String(50), nullable=False)  # classifier, continuity
    active_tool = Column("active_skill", String(100), nullable=True)
    probabilities = Column(JSON, default={})
    intents = Column(JSON, default=[])
    user_id = Column(String(255), nullable=True)
    # Implicit feedback: did the user continue with this tool or switch?
    was_correct = Column(Boolean, nullable=True)  # set later by feedback loop
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class AgentClassifierModel(Base):
    """Persisted trained ML classifier for agent type routing."""
    __tablename__ = "agent_classifier_models"

    id = Column(Integer, primary_key=True, autoincrement=True)
    version = Column(Integer, nullable=False, default=1)
    model_blob = Column(LargeBinary, nullable=False)
    n_samples = Column(Integer, default=0)
    train_accuracy = Column(Float, default=0.0)
    cv_accuracy = Column(Float, default=0.0)
    stats_json = Column(JSON, default={})
    is_active = Column(Boolean, default=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class AgentActiveSample(Base):
    """Active learning sample for agent type predictions."""
    __tablename__ = "agent_active_samples"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_message = Column(Text, nullable=False)
    predicted_agent = Column(String(50), nullable=True)
    confidence = Column(Float, nullable=False)
    method = Column(String(50), nullable=False)
    probabilities = Column(JSON, default={})
    user_id = Column(String(255), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)



class ChatMedia(Base):
    """Media the assistant generated (images, speech...), served at /resonant-chat/media/{id} to its owner."""
    __tablename__ = "chat_media"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    mime = Column(String(100), nullable=False)
    data = Column(LargeBinary, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)



class AssistantSettings(Base):
    """Per-user assistant permissions: which kinds of changes it may make without asking (autonomy)."""
    __tablename__ = "assistant_settings"

    user_id = Column(UUID(as_uuid=True), primary_key=True)
    autonomy = Column(JSON, nullable=False, default=dict)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
