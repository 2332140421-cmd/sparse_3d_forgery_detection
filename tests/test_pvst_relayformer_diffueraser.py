from research_tools.xyz_pilot.relayformer_diffueraser import contiguous


def test_noncontiguous_source_frames_are_not_joined():
    assert contiguous([21, 0, 2, 1, 20, 5]) == [[0, 1, 2], [5], [20, 21]]
    assert contiguous([]) == []
