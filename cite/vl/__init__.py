"""Models on the vision-language backbone: the teacher, one-shot CITE and replayable evidence pursuit."""
from .backbone import cell_of_rows, load_processor, load_vl, mask_query_images, overview_image, tiny_vl
from .data import VLCollator, center_saliency, occlusion_relevance, to_device
from .inputs import Item, encode, messages
from .one_shot import VLCite
from .pooldata import PoolData
from .pursuit import PursuitPolicy, VLPursuit, policy_targets_loss, reveal_order, sample_cards
from .teacher import VLTeacher
