class Node:
    def __init__(self,key=None,value=None):
        self.key=key
        self.value=value
        self.next=None
        self.prev=None

class LRUCache:
    def __init__(self,capacity):
        self.capacity=capacity
        self.map={}
        self.head=Node()
        self.tail=Node()
        self.head.next=self.tail
        self.tail.prev=self.head

    def _remove(self,node):
        node.prev.next=node.next
        node.next.prev=node.prev

    def _add_front(self,node):
        first=self.head.next
        self.head.next=node
        node.prev=self.head
        node.next=first
        first.prev=node
    
    def get(self,key):
        if key not in self.map:
            return None
        node=self.map[key]
        self._remove(node)
        self._add_front(node)
        return node.value
    
    def put(self,key,value):
        if key in self.map:
            node=self.map[key]
            self._remove(node)
        nnode=Node(key,value)
        self._add_front(nnode)
        self.map[key]=nnode
        if len(self.map)>self.capacity:
            old=self.tail.prev
            self._remove(old)
            del self.map[old.key]

if __name__ == "__main__":
    c = LRUCache(2)
    c.put("A", 1)
    c.put("B", 2)
    print(c.get("A"))   
    c.put("C", 3)
    print(c.get("B"))   
    print(c.get("C"))   


