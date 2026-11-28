"""Modelos de la base de conocimiento (fuente de verdad del perfil)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MONTH = r"^\d{4}-(0[1-9]|1[0-2])$"


class Contact(BaseModel):
    email: str | None = None
    linkedin: str | None = None


class Highlight(BaseModel):
    id: str
    title: str
    text: str
    project_ref: str | None = None


class Role(BaseModel):
    id: str
    title: str
    company: str
    context: str | None = None
    start: str = Field(pattern=MONTH)
    end: str | None = Field(default=None, pattern=MONTH)
    highlights: list[Highlight] = []


class Education(BaseModel):
    degree: str
    institution: str


class Certification(BaseModel):
    name: str
    issuer: str
    verify_url: str | None = None


class CV(BaseModel):
    name: str
    preferred_name: str
    headline: str
    location: str
    contact: Contact
    profile: str
    roles: list[Role]
    education: list[Education]
    certifications: list[Certification]
    skills: dict[str, list[str]]


class ProjectSection(BaseModel):
    title: str
    text: str


class ProjectCard(BaseModel):
    id: str
    title: str
    role_ref: str
    period: str
    stack: list[str] = []
    visibility: Literal["public", "private"] = "public"
    private_terms: list[str] = []
    sections: list[ProjectSection] = []
