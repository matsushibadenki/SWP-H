class LIFNeuron:
    def __init__(self, neuron_id: int, is_slow: bool = False):
        self.id = neuron_id
        self.v = 0.0
        self.leak_rate = 0.9999 if is_slow else 0.7
        self.threshold = 1.0
        self.last_spike_time = -1.0
        self.last_update_time = 0.0

    def update_and_get_voltage(self, current_time: float) -> float:
        if self.v > 0:
            dt = current_time - self.last_update_time
            if dt > 0:
                self.v *= (self.leak_rate ** dt)
                if self.v < 0.001:
                    self.v = 0.0
        self.last_update_time = current_time
        return self.v

    def add_stimulus(self, amount: float, current_time: float) -> bool:
        self.update_and_get_voltage(current_time)
        self.v += amount
        if self.v >= self.threshold:
            self.v = 0.0
            self.last_spike_time = current_time
            return True
        return False

