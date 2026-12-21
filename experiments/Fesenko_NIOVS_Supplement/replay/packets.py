"""Real-time, one-packet-at-a-time replay interface with no history input."""
def as_messages(events):
    # Replay decoding is finished BEFORE timing. Only a receiver's inputs are supplied.
    return tuple((int(s),int(m),int(p),int(a),z,k) for s,m,p,a,z,k in zip(*events))
def receive(window,T,messages):
    update=window.push_packet
    for event in messages:
        update(*event)
    window.close(T)

