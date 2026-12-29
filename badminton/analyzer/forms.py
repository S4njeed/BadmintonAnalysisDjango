"""Forms for the Analyzer app."""

import os

from django import forms
from django.conf import settings
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.models import User
from django.core.exceptions import ValidationError
from django.utils.translation import gettext_lazy as _
from .models import ALLOWED_VIDEO_EXTENSIONS, VideoAnalysis

_MP4_MOV_ATOMS = (b'ftyp', b'moov', b'mdat', b'wide', b'free')


def _has_valid_video_magic(header: bytes, ext: str) -> bool:
    if len(header) < 12:
        return False
    if ext in ('mp4', 'mov'):
        return header[4:8] in _MP4_MOV_ATOMS
    if ext == 'avi':
        return header[:4] == b'RIFF' and header[8:12] == b'AVI '
    if ext in ('mkv', 'webm'):
        return header[:4] == b'\x1a\x45\xdf\xa3'
    return False


class VideoUploadForm(forms.ModelForm):
    """Form for uploading and configuring video analysis."""
    
    class Meta:
        model = VideoAnalysis
        fields = [
            'input_video',
            'shot_type',
            'dominant_hand',
            'process_interval',
            'source_fps',
            'enable_3d_court_world',
            'court_region',
        ]
        widgets = {
            'process_interval': forms.NumberInput(attrs={
                'min': 1,
                'max': 10,
                'step': 1,
            }),
            'source_fps': forms.NumberInput(attrs={
                'step': 0.1,
                'placeholder': 'Auto-detect',
            }),
            'enable_3d_court_world': forms.CheckboxInput(),
            'court_region': forms.Select(),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields['court_region'].required = False
        self.fields['court_region'].initial = 'full'
        self.fields['dominant_hand'].required = False
        self.fields['dominant_hand'].initial = 'right'

        # Add Bootstrap classes
        for field_name, field in self.fields.items():
            if field_name == 'enable_3d_court_world':
                field.widget.attrs['class'] = 'form-check-input'
            elif field_name == 'court_region':
                field.widget.attrs['class'] = 'form-select'
            else:
                field.widget.attrs['class'] = 'form-control'

        # Customize file input
        self.fields['input_video'].widget.attrs.update({
            'class': 'form-control-file',
            'accept': 'video/*',
        })

        # Shot type as grouped <optgroup> select (30 modes across 8 families)
        self.fields['shot_type'].widget = forms.Select(
            choices=VideoAnalysis.SHOT_GROUPS
        )
        self.fields['shot_type'].widget.attrs['class'] = 'form-select'

        # Dominant hand as radio buttons
        self.fields['dominant_hand'].widget = forms.RadioSelect(
            choices=VideoAnalysis.DOMINANT_HAND_CHOICES
        )
        self.fields['dominant_hand'].widget.attrs['class'] = 'form-check-input'

    def clean_court_region(self):
        return self.cleaned_data.get('court_region') or 'full'

    def clean_dominant_hand(self):
        val = self.cleaned_data.get('dominant_hand') or 'right'
        return val if val in dict(VideoAnalysis.DOMINANT_HAND_CHOICES) else 'right'

    def clean_input_video(self):
        uploaded = self.cleaned_data.get('input_video')
        if not uploaded:
            return uploaded

        max_size = int(getattr(settings, 'MAX_UPLOAD_SIZE', 100 * 1024 * 1024))
        if uploaded.size > max_size:
            raise ValidationError(
                _('File too large. Maximum allowed size is %(mb)d MB.') % {'mb': max_size // (1024 * 1024)}
            )

        ext = os.path.splitext(getattr(uploaded, 'name', '') or '')[1].lower().lstrip('.')
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            allowed_str = ', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))
            raise ValidationError(
                _('Unsupported file extension. Allowed video formats: %(fmts)s.') % {'fmts': allowed_str}
            )

        pos = uploaded.tell() if hasattr(uploaded, 'tell') else 0
        try:
            header = uploaded.read(16)
        finally:
            if hasattr(uploaded, 'seek'):
                uploaded.seek(pos)

        if not _has_valid_video_magic(header or b'', ext):
            raise ValidationError(_('Uploaded file does not appear to be a valid video file.'))

        return uploaded


class SignUpForm(UserCreationForm):
    """Form for user registration."""
    email = forms.EmailField(max_length=254, help_text=_('Required. Inform a valid email address.'))

    class Meta(UserCreationForm.Meta):
        model = User
        fields = UserCreationForm.Meta.fields + ('email',)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Add Bootstrap classes
        for field_name, field in self.fields.items():
            field.widget.attrs['class'] = 'form-control'


